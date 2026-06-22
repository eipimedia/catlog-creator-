"""
EiPi Virtual Trial Room — backend API.

Flow mirrors the frontend:
  1. POST /api/session            choose model + body type      -> session_id
  2. POST /api/session/{id}/photo   upload the person photo
  3. POST /api/session/{id}/garment upload the garment photo
  4. POST /api/session/{id}/generate  run the try-on            -> 5 look frames
  5. GET  /api/session/{id}/results   fetch the looks again

Images are stored on disk under ./storage/<session> and served from /uploads.
Session + look records persist in MongoDB (see db.py).
"""
import os
import uuid
import shutil
import datetime
import io
import zipfile

import httpx

from fastapi import FastAPI, UploadFile, File, HTTPException, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel

from dotenv import load_dotenv
load_dotenv()

from db import db, BACKEND
from providers import get_provider, MockProvider

BASE = os.path.dirname(os.path.abspath(__file__))
# Generated images + DB live OUTSIDE the app folder so reinstalling the code
# (rm -rf + unzip) never wipes catalog history. Override with STORAGE_DIR if needed.
STORAGE = os.getenv("STORAGE_DIR") or os.path.join(os.path.expanduser("~"), ".eipi-catalog", "storage")
FRONTEND = os.path.join(BASE, "frontend", "index.html")
os.makedirs(STORAGE, exist_ok=True)

app = FastAPI(title="EiPi Virtual Trial Room API", version="1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],          # tighten to your domain in production
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/uploads", StaticFiles(directory=STORAGE), name="uploads")

provider = get_provider()


@app.get("/")
async def index():
    return FileResponse(FRONTEND, headers={"Cache-Control": "no-store, max-age=0"})

MODELS = [
    {"id": 0, "name": "Mira", "tag": "Editorial"},
    {"id": 1, "name": "Lea", "tag": "Runway"},
    {"id": 2, "name": "Dev", "tag": "Studio"},
]
BUILDS = [
    {"id": 0, "name": "Petite"}, {"id": 1, "name": "Slim"},
    {"id": 2, "name": "Average"}, {"id": 3, "name": "Athletic"},
    {"id": 4, "name": "Curvy"}, {"id": 5, "name": "Plus"},
]


def now():
    return datetime.datetime.utcnow().isoformat()


class SessionIn(BaseModel):
    model: int = 0
    build: int = 2
    model_id: str = ""
    outfit_id: str = ""
    fit: str = "regular"
    pipeline: str = "twophase"   # "twophase" (5&6 first) | "sequential" (original)


MODELS_DIR = os.path.join(STORAGE, "models")
os.makedirs(MODELS_DIR, exist_ok=True)


@app.get("/api/models")
async def list_models():
    """Saved model poses (persist on disk, constant across restarts)."""
    out = []
    async for m in db.models.find({}):
        out.append({"id": m["_id"], "pose": m.get("pose", "Pose"),
                    "builtin": bool(m.get("builtin")),
                    "url": f"/uploads/models/{os.path.basename(m['file'])}"})
    # builtins first (stable order), then any custom additions
    out.sort(key=lambda x: (not x["builtin"], x["id"]))
    return {"models": out}


try:
    import pillow_heif
    pillow_heif.register_heif_opener()  # lets Pillow read iPhone .HEIC photos
    try:
        pillow_heif.register_avif_opener()  # and .avif images from the web
    except Exception:
        pass
except Exception:
    pass
from PIL import Image as _PILImage
from io import BytesIO as _BytesIO


def _write_image(raw, out_dir, base):
    """Save image bytes as a browser-friendly JPG (converts HEIC/PNG/WebP).
    Falls back to raw bytes if the data isn't a decodable image."""
    os.makedirs(out_dir, exist_ok=True)
    try:
        im = _PILImage.open(_BytesIO(raw)).convert("RGB")
        path = os.path.join(out_dir, base + ".jpg")
        im.save(path, "JPEG", quality=90)
        return path
    except Exception:
        path = os.path.join(out_dir, base + ".bin")
        with open(path, "wb") as f:
            f.write(raw)
        return path


@app.post("/api/models")
async def add_model(file: UploadFile = File(...), pose: str = Form("Pose")):
    mid = uuid.uuid4().hex[:12]
    path = _write_image(await file.read(), MODELS_DIR, mid)
    await db.models.insert_one({"_id": mid, "pose": pose or "Pose",
                                "file": path, "created_at": now()})
    return {"id": mid, "pose": pose or "Pose",
            "url": f"/uploads/models/{os.path.basename(path)}"}


@app.delete("/api/models/{mid}")
async def delete_model(mid: str):
    m = await db.models.find_one({"_id": mid})
    if not m:
        raise HTTPException(404, "model not found")
    if m.get("builtin"):
        raise HTTPException(403, "built-in models are permanent and cannot be deleted")
    try:
        os.remove(m["file"])
    except OSError:
        pass
    await db.models.delete_one({"_id": mid})
    return {"ok": True}


def _ext_for(ctype):
    if "png" in ctype:
        return ".png"
    if "webp" in ctype:
        return ".webp"
    return ".jpg"


class UrlIn(BaseModel):
    url: str
    pose: str = "Model"


@app.post("/api/models/from-url")
async def model_from_url(b: UrlIn):
    """Save a model image from any image URL (the server downloads it)."""
    mid = uuid.uuid4().hex[:12]
    async with httpx.AsyncClient(timeout=60, follow_redirects=True) as c:
        r = await c.get(b.url, headers={"User-Agent": "Mozilla/5.0"})
        r.raise_for_status()
        path = _write_image(r.content, MODELS_DIR, mid)
    await db.models.insert_one({"_id": mid, "pose": b.pose or "Model",
                                "file": path, "created_at": now()})
    return {"id": mid, "pose": b.pose or "Model",
            "url": f"/uploads/models/{os.path.basename(path)}"}


class SeedIn(BaseModel):
    count: int = 25
    source: str = "https://i.pravatar.cc/600?img={n}"
    urls: list = []


@app.post("/api/models/seed")
async def seed_models(b: SeedIn):
    """Bulk-add sample models. Pass `urls` to use your own, or a `count`
    to pull that many from `source` (default: varied portrait photos)."""
    angles = ["Front", "Left side", "Right side", "Three quarter", "Back"]
    if b.urls:
        urls = list(b.urls)
    else:
        n = max(1, min(int(b.count), 200))
        urls = [b.source.replace("{n}", str((i % 70) + 1)) for i in range(n)]
    added, errors = 0, []
    async with httpx.AsyncClient(timeout=60, follow_redirects=True) as c:
        for i, u in enumerate(urls):
            try:
                r = await c.get(u, headers={"User-Agent": "Mozilla/5.0"})
                r.raise_for_status()
                mid = uuid.uuid4().hex[:12]
                path = _write_image(r.content, MODELS_DIR, mid)
                await db.models.insert_one({
                    "_id": mid, "pose": f"Model {i+1:02d} {angles[i % 5]}",
                    "file": path, "created_at": now(),
                })
                added += 1
            except Exception as e:
                errors.append(str(e)[:90])
    return {"added": added, "requested": len(urls), "errors": errors[:3]}


SEED_MODELS_DIR = os.path.join(BASE, "builtin_models")


@app.on_event("startup")
async def _ensure_builtin_models():
    """Hardcoded, permanent model library. These load from ./builtin_models on
    every startup with fixed ids and are flagged builtin:true so they can never
    be deleted from the UI or API. Idempotent: re-runs just refresh them."""
    try:
        if not os.path.isdir(SEED_MODELS_DIR):
            return
        files = sorted(f for f in os.listdir(SEED_MODELS_DIR)
                       if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp")))
        for i, fn in enumerate(files, 1):
            bid = f"builtin-{i:02d}"
            with open(os.path.join(SEED_MODELS_DIR, fn), "rb") as fh:
                raw = fh.read()
            # deterministic on-disk name so the URL is stable across restarts
            try:
                im = _PILImage.open(_BytesIO(raw)).convert("RGB")
                path = os.path.join(MODELS_DIR, bid + ".jpg")
                im.save(path, "JPEG", quality=90)
            except Exception:
                path = os.path.join(MODELS_DIR, bid + ".jpg")
                with open(path, "wb") as f:
                    f.write(raw)
            # Insert if missing, else refresh (no upsert dependency).
            existing = await db.models.find_one({"_id": bid})
            doc = {"_id": bid, "pose": f"Model {i:02d}", "file": path,
                   "builtin": True, "created_at": now()}
            if existing:
                await db.models.update_one({"_id": bid}, {"$set": doc})
            else:
                await db.models.insert_one(doc)
        print(f"[builtin] ensured {len(files)} permanent models")
    except Exception as e:
        print(f"[builtin] skipped: {e}")


OUTFITS_DIR = os.path.join(STORAGE, "outfits")
os.makedirs(OUTFITS_DIR, exist_ok=True)


@app.get("/api/outfits")
async def list_outfits():
    """Saved outfits (persist on disk, constant across restarts)."""
    out = []
    async for o in db.outfits.find({}):
        out.append({"id": o["_id"], "name": o.get("name", "Outfit"),
                    "url": f"/uploads/outfits/{os.path.basename(o['file'])}"})
    out.sort(key=lambda x: x["id"])
    return {"outfits": out}


@app.post("/api/outfits")
async def add_outfit(file: UploadFile = File(...), name: str = Form("Outfit")):
    oid = uuid.uuid4().hex[:12]
    path = _write_image(await file.read(), OUTFITS_DIR, oid)
    await db.outfits.insert_one({"_id": oid, "name": name or "Outfit",
                                 "file": path, "created_at": now()})
    return {"id": oid, "name": name or "Outfit",
            "url": f"/uploads/outfits/{os.path.basename(path)}"}


@app.delete("/api/outfits/{oid}")
async def delete_outfit(oid: str):
    o = await db.outfits.find_one({"_id": oid})
    if not o:
        raise HTTPException(404, "outfit not found")
    try:
        os.remove(o["file"])
    except OSError:
        pass
    await db.outfits.delete_one({"_id": oid})
    return {"ok": True}


@app.get("/api/health")
async def health():
    return {"status": "ok", "provider": provider.name, "db": BACKEND, "time": now()}


@app.get("/api/catalog")
async def catalog():
    return {"models": MODELS, "builds": BUILDS}


@app.post("/api/session")
async def create_session(s: SessionIn):
    sid = uuid.uuid4().hex[:12]
    model_image = None
    if s.model_id:
        m = await db.models.find_one({"_id": s.model_id})
        if m:
            model_image = m["file"]
    garment = None
    if s.outfit_id:
        o = await db.outfits.find_one({"_id": s.outfit_id})
        if o:
            garment = o["file"]
    await db.sessions.insert_one({
        "_id": sid, "model": s.model, "build": s.build,
        "model_id": s.model_id or None, "model_image": model_image,
        "outfit_id": s.outfit_id or None,
        "person": None, "garment": garment, "status": "draft",
        "fit": (s.fit or "regular").lower(),
        "pipeline": (s.pipeline or "twophase").lower(),
        "job_id": None, "created_at": now(),
    })
    return {"session_id": sid, "status": "draft"}


async def _save(sid, file, kind):
    sess = await db.sessions.find_one({"_id": sid})
    if not sess:
        raise HTTPException(404, "session not found")
    d = os.path.join(STORAGE, sid)
    path = _write_image(await file.read(), d, kind)
    await db.sessions.update_one({"_id": sid}, {"$set": {kind: path}})
    return path


@app.post("/api/session/{sid}/photo")
async def upload_photo(sid: str, file: UploadFile = File(...)):
    await _save(sid, file, "person")
    return {"ok": True, "field": "person"}


@app.post("/api/session/{sid}/garment")
async def upload_garment(sid: str, file: UploadFile = File(...)):
    await _save(sid, file, "garment")
    return {"ok": True, "field": "garment"}


@app.post("/api/session/{sid}/garment-back")
async def upload_garment_back(sid: str, file: UploadFile = File(...)):
    await _save(sid, file, "garment_back")
    return {"ok": True, "field": "garment_back"}


@app.post("/api/session/{sid}/garments")
async def upload_garments(sid: str, files: list[UploadFile] = File(...)):
    """Upload up to 5 garment photos (front, back, detail shots). The first is
    treated as the primary/front. Stored as a list on the session."""
    sess = await db.sessions.find_one({"_id": sid})
    if not sess:
        raise HTTPException(404, "session not found")
    d = os.path.join(STORAGE, sid)
    paths = []
    for idx, f in enumerate(files[:5]):
        paths.append(_write_image(await f.read(), d, f"garment_{idx}"))
    if not paths:
        raise HTTPException(400, "no garment images provided")
    await db.sessions.update_one(
        {"_id": sid}, {"$set": {"garments": paths, "garment": paths[0]}})
    return {"ok": True, "count": len(paths)}


async def _run_engine(sess, sid):
    """Run the real engine; on any failure fall back to the mock and keep the
    error so the UI can show why. Returns (frames, provider_label, error_str)."""
    out = os.path.join(STORAGE, sid, "looks")
    model_img = sess.get("model_image")
    person_img = sess.get("person")
    # Changing-room logic: the uploaded person is the SUBJECT (their face AND
    # body type). If a model is also chosen, it's used only as a pose/framing
    # reference. Person-only or model-only just dresses that one subject.
    subject = person_img or model_img
    # NOTE: passing the model as a 3rd "pose reference" image caused the model's OWN
    # clothing to bleed into the result (the selected garment was ignored). A clean
    # 2-image try-on (subject + garment) reliably applies the chosen outfit, with the
    # 5 angles still driven by text. So we do not use a pose-reference image.
    pose_ref = None
    err = None
    try:
        kw = {}
        if provider.name == "openai":
            if pose_ref:
                kw["pose_ref_path"] = pose_ref
            kw["fit"] = sess.get("fit") or "regular"
            kw["pipeline"] = sess.get("pipeline") or "twophase"
            garments = sess.get("garments") or (
                [sess["garment"]] if sess.get("garment") else [])
            if sess.get("garment_back") and sess.get("garment_back") not in garments:
                garments = garments + [sess.get("garment_back")]
            if garments:
                kw["garment_paths"] = garments
            # NOTE: fit reference image intentionally NOT sent. This prompt set
            # drives fit via text ({FIT_TYPE}); inputs are face + garment photos.
        frames = await provider.generate(
            subject, sess.get("garment"), out, sess["build"], **kw
        )
        used = provider.name
    except Exception as e:
        err = f"{type(e).__name__}: {e}"
        print(f"[engine] provider '{provider.name}' failed: {e!r} -> mock fallback")
        frames = await MockProvider().generate(
            subject, sess.get("garment"), out, sess["build"]
        )
        used = f"{provider.name}-fallback-mock"
    for fr in frames:
        fr["url"] = f"/uploads/{sid}/looks/{fr['file']}"
    return frames, used, err


@app.post("/api/session/{sid}/preview")
async def preview(sid: str):
    """Generate the look once and return the hero frame for review.
    The full set is cached so the follow-up generate costs no extra engine call."""
    sess = await db.sessions.find_one({"_id": sid})
    if not sess:
        raise HTTPException(404, "session not found")
    if not (sess.get("person") or sess.get("model_image")):
        raise HTTPException(400, "choose a model or upload a photo first")

    frames, used, err = await _run_engine(sess, sid)
    job_id = uuid.uuid4().hex[:12]
    await db.looks.insert_one({
        "_id": job_id, "session_id": sid, "provider": used,
        "frames": frames, "error": err, "created_at": now(),
    })
    await db.sessions.update_one({"_id": sid}, {"$set": {"preview_job": job_id}})
    return {"job_id": job_id, "provider": used, "error": err,
            "hero": frames[0], "frames": frames}


@app.post("/api/session/{sid}/generate")
async def generate(sid: str):
    sess = await db.sessions.find_one({"_id": sid})
    if not sess:
        raise HTTPException(404, "session not found")
    if not (sess.get("person") or sess.get("model_image")):
        raise HTTPException(400, "choose a model or upload a photo first")

    # Reuse a preview that was already generated for this session (no 2nd call).
    pj = sess.get("preview_job")
    if pj:
        job = await db.looks.find_one({"_id": pj})
        if job:
            await db.sessions.update_one(
                {"_id": sid},
                {"$set": {"status": "complete", "job_id": pj},
                 "$unset": {"preview_job": ""}},
            )
            return {"job_id": pj, "status": "complete", "provider": job["provider"],
                    "error": job.get("error"), "frames": job["frames"]}

    frames, used, err = await _run_engine(sess, sid)
    job_id = uuid.uuid4().hex[:12]
    await db.looks.insert_one({
        "_id": job_id, "session_id": sid, "provider": used,
        "frames": frames, "error": err, "created_at": now(),
    })
    await db.sessions.update_one(
        {"_id": sid}, {"$set": {"status": "complete", "job_id": job_id}}
    )
    return {"job_id": job_id, "status": "complete", "provider": used,
            "error": err, "frames": frames}


@app.get("/api/session/{sid}/results")
async def results(sid: str):
    sess = await db.sessions.find_one({"_id": sid})
    if not sess or not sess.get("job_id"):
        raise HTTPException(404, "no results for this session")
    job = await db.looks.find_one({"_id": sess["job_id"]})
    return {"job_id": job["_id"], "provider": job["provider"], "frames": job["frames"]}


@app.get("/api/sessions")
async def list_sessions():
    """Admin view — proves persistence by listing what the DB holds."""
    out = []
    async for s in db.sessions.find({}):
        out.append({
            "session_id": s["_id"], "model": s["model"], "build": s["build"],
            "has_person": bool(s.get("person")), "has_garment": bool(s.get("garment")),
            "status": s["status"], "job_id": s.get("job_id"), "created_at": s["created_at"],
        })
    return {"count": len(out), "sessions": out}


class DownloadIn(BaseModel):
    sessions: list = []


@app.post("/api/download")
async def download_zip(b: DownloadIn):
    """Zip every generated image across the given sessions (one folder per fit)."""
    buf = io.BytesIO()
    n = 0
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for sid in b.sessions:
            sess = await db.sessions.find_one({"_id": sid})
            if not sess:
                continue
            fit = (sess.get("fit") or "look").lower()
            job = sess.get("preview_job") or sess.get("job_id")
            look = await db.looks.find_one({"_id": job}) if job else None
            if not look:
                continue
            for fr in look.get("frames", []):
                fpath = os.path.join(STORAGE, sid, "looks", fr.get("file", ""))
                if fr.get("file") and os.path.exists(fpath):
                    key = str(fr.get("pose", "shot")).replace(" ", "_").lower()
                    z.writestr(f"{fit}/{fit}_{key}.jpg", open(fpath, "rb").read())
                    n += 1
    if n == 0:
        raise HTTPException(404, "no generated images found for these sessions")
    buf.seek(0)
    return Response(content=buf.getvalue(), media_type="application/zip",
                    headers={"Content-Disposition": 'attachment; filename="catalog.zip"'})


@app.get("/api/history")
async def history():
    """Recent generations for the History panel (newest first)."""
    out = []
    async for lk in db.looks.find({}):
        frames = lk.get("frames", [])
        if not frames:
            continue
        sess = await db.sessions.find_one({"_id": lk.get("session_id")})
        out.append({
            "id": lk["_id"],
            "session_id": lk.get("session_id"),
            "name": lk.get("name", ""),
            "fit": ((sess.get("fit") if sess else None) or "look"),
            "provider": lk.get("provider"),
            "created_at": lk.get("created_at"),
            "thumb": frames[0].get("url"),
            "count": len(frames),
            "frames": frames,
        })
    out.sort(key=lambda x: x.get("created_at") or "", reverse=True)
    return {"history": out[:200]}


class RenameIn(BaseModel):
    name: str = ""


@app.post("/api/history/{look_id}/rename")
async def rename_look(look_id: str, body: RenameIn):
    """Save/rename a catalog so the user can find it by name later."""
    lk = await db.looks.find_one({"_id": look_id})
    if not lk:
        raise HTTPException(404, "look not found")
    await db.looks.update_one({"_id": look_id}, {"$set": {"name": (body.name or "").strip()[:80]}})
    return {"ok": True, "id": look_id, "name": (body.name or "").strip()[:80]}


@app.delete("/api/history/{look_id}")
async def delete_look(look_id: str):
    """Remove a catalog from History (e.g. a bad generation)."""
    res = await db.looks.delete_one({"_id": look_id})
    return {"ok": True, "deleted": getattr(res, "deleted_count", 1)}
