"""
Try-on providers. No paid API required by default.

Selection (get_provider, by priority):
  1. TRYON_URL set        -> SelfHostedProvider: your own GPU model server
                             (tryon-server/, runs CatVTON/IDM-VTON). No per-call fee.
  2. FASHN_API_KEY set    -> FashnProvider: hosted FASHN API (optional, paid).
  3. otherwise (default)  -> LocalCompositeProvider: real garment-on-person
                             compositing on CPU. No API, no GPU, no downloads.

All providers return the same 5-frame lookbook via render_frames().
"""
import os
import base64
import asyncio
import mimetypes
from io import BytesIO

import httpx
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageDraw

try:
    import pillow_heif
    pillow_heif.register_heif_opener()  # allow Pillow to read iPhone .HEIC here too
    try:
        pillow_heif.register_avif_opener()  # and .avif images from the web
    except Exception:
        pass
except Exception:
    pass


def _safe_open(path):
    """Open an image, or return a neutral placeholder if it can't be read
    (e.g. a HEIC saved before HEIC support, or a corrupt file)."""
    try:
        return Image.open(path).convert("RGB")
    except Exception:
        img = Image.new("RGB", (768, 1024), (228, 233, 224))
        d = ImageDraw.Draw(img)
        d.text((40, 40), "image unavailable", fill=(110, 122, 96))
        return img

FASHN_BASE = os.getenv("FASHN_BASE_URL", "https://api.fashn.ai/v1")
OPENAI_BASE = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")

# --- Global task runner: cap concurrent image-generation calls across the whole
# app so parallel multi-fit batches never storm the API or stall. The semaphore's
# wait queue gives fair FIFO scheduling; failed/throttled calls retry with backoff.
OPENAI_MAX_CONCURRENCY = int(os.getenv("OPENAI_MAX_CONCURRENCY", "6"))
_img_sem = None

# --- Auditor layer: after a shot renders, a vision model checks that logos /
# prints / text / lines match the reference garment in content AND position. Only
# on a FAIL is the shot re-generated with a strengthened correction prompt; a PASS
# keeps the base prompt untouched. Disable with OPENAI_AUDIT=0.
OPENAI_AUDIT = os.getenv("OPENAI_AUDIT", "1") not in ("0", "false", "no", "")
OPENAI_AUDIT_MODEL = os.getenv("OPENAI_AUDIT_MODEL", "gpt-4o-mini")
OPENAI_AUDIT_RETRIES = int(os.getenv("OPENAI_AUDIT_RETRIES", "2"))

# Stylist pre-pass: a vision model looks at the uploaded garment ONCE and picks a
# single bottom-wear (colour + type + fit). That one phrase is injected into the
# {BOTTOM_WEAR} slot of all 4 model-shot prompts so every shot wears the SAME
# bottoms. Disable with OPENAI_STYLIST=0. Fallback phrase used on any failure.
OPENAI_STYLIST = os.getenv("OPENAI_STYLIST", "1") not in ("0", "false", "no", "")
OPENAI_STYLIST_MODEL = os.getenv("OPENAI_STYLIST_MODEL", OPENAI_AUDIT_MODEL)
BOTTOM_FALLBACK = os.getenv("OPENAI_BOTTOM_FALLBACK",
                            "clean mid-indigo regular-fit denim jeans")


def _get_img_sem():
    global _img_sem
    if _img_sem is None:
        _img_sem = asyncio.Semaphore(OPENAI_MAX_CONCURRENCY)
    return _img_sem

FIT_NAME = {"slim": "Slim fit", "regular": "Regular fit",
            "oversize": "Oversized fit", "boxy": "Boxy fit"}


def _ft(fit):
    return FIT_NAME.get((fit or "regular").lower(), "Regular fit")


# Stylist bottom-wear chosen by colour theory (NOT a blue-denim default).
_BOTTOMS = (
"Style the model like a professional fashion stylist and choose the bottom-wear using colour "
"theory and colour psychology, never a fixed default. Read the main colour of the top-wear "
"and pick premium, regular-fit bottoms that form a balanced, harmonious, editorial pairing "
"in which the top-wear stays the hero:\n"
"- Black, charcoal, grey or dark muted tops: warm neutral bottoms such as beige, stone, "
"sand, taupe, cream or light khaki trousers.\n"
"- White, cream or light tops: mid-tone or darker neutrals such as grey, charcoal, olive or "
"deep indigo.\n"
"- Earthy or warm tops (brown, rust, olive, mustard): complementary neutrals such as cream, "
"beige or stone.\n"
"- Bright or saturated tops: muted neutral bottoms (grey, beige or black) so the colour "
"stays on the top.\n"
"Do not default to blue denim. Bottoms must be regular fit, clean, premium, and always "
"secondary to the top-wear. Finish with clean premium footwear such as leather loafers or "
"minimal white sneakers."
)

# ---------------------------------------------------------------------------
# Six catalog prompts (user-authored, strict "single source of truth" set).
# The prompt does NOT describe the garment; it forces the model to treat the
# uploaded garment photos as the product spec and forbids reinterpretation.
# Placeholders are filled at runtime via _fill():
#   {FACE_IMAGE_NUMBER}    -> the uploaded model face image
#   {FIT_IMAGE_NUMBER}     -> the selected fit setting (text fit; no fit image)
#   {GARMENT_IMAGE_NUMBERS}-> the uploaded garment reference images
#   {FIT_TYPE}             -> readable fit name (Slim/Regular/Oversized/Boxy fit)
# ---------------------------------------------------------------------------

def _fill(template, fit):
    return (template
            .replace("{FACE_IMAGE_NUMBER}", "the uploaded model face image")
            .replace("{FIT_IMAGE_NUMBER}", "the selected fit setting")
            .replace("{GARMENT_IMAGE_NUMBERS}", "the uploaded garment reference images")
            .replace("{FIT_TYPE}", _ft(fit)))


_FRONT_FULL = """Create a hyper-realistic premium e-commerce catalog photograph.

Inputs:
- {FACE_IMAGE_NUMBER}: selected model face reference
- {FIT_IMAGE_NUMBER}: selected fit/body reference
- {GARMENT_IMAGE_NUMBERS}: uploaded garment reference images

Before generating the image, carefully analyze all uploaded garment reference images as the single source of truth for the garment.

Internally identify and preserve the exact garment category, silhouette, fit, colors, color-blocking, panel shapes, prints, graphics, logos, badges, text, numbers, trims, labels, patches, collar, neckline, ribbing, sleeve shape, hem, seams, stitching, fabric texture, fabric weight, wrinkles, drape, and construction details.

Do not invent, simplify, replace, stylize, mirror, rotate, remove, resize, or relocate any garment detail.

If a detail is visible in any uploaded garment reference image, it must appear in the correct place whenever that side of the garment is visible.

Use the selected model face from {FACE_IMAGE_NUMBER}. Preserve the same character identity, face shape, skin tone, hairstyle, grooming, and neutral expression.

Use the selected fit reference from {FIT_IMAGE_NUMBER}. Apply the selected fit: {FIT_TYPE}. Keep the same general body type and realistic garment drape.

Style the model in {BOTTOM_WEAR}. Keep this exact bottom-wear in the shot: same colour, same type, regular fit, clean and premium, and always secondary to the garment. Do not change or restyle the bottoms.

Shot type: front full body. The model faces the camera, full body visible from head to shoes, relaxed catalog pose, hands naturally in pockets or by sides. The front of the top-wear must be clearly visible and accurate.

Background: seamless pale cool-grey studio wall and grey floor, soft diffused catalog lighting, gentle realistic shadows.

Output: vertical 4:5 hyper-realistic catalog image."""


_FRONT_MID = """Create a hyper-realistic premium e-commerce catalog photograph.

Inputs:
- {FACE_IMAGE_NUMBER}: selected model face reference
- {FIT_IMAGE_NUMBER}: selected fit/body reference
- {GARMENT_IMAGE_NUMBERS}: uploaded garment reference images

Analyze all uploaded garment reference images as the single source of truth. Preserve the exact garment design, colors, paneling, prints, graphics, logos, trims, labels, stitching, fabric texture, fit, and construction.

Do not invent, simplify, stylize, mirror, rotate, remove, resize, or relocate any garment detail.

Use the selected model face from {FACE_IMAGE_NUMBER}. Preserve character identity, hairstyle, skin tone, grooming, and neutral expression.

Use the selected fit reference from {FIT_IMAGE_NUMBER}. Apply fit: {FIT_TYPE}.

Style the model in {BOTTOM_WEAR}. Keep this exact bottom-wear: same colour, same type, regular fit, clean and premium, secondary to the garment. Do not change or restyle the bottoms.

Shot type: front mid-close. Crop from head to upper thigh or waist. The model faces the camera. The front garment must be the hero. Neckline, collar, chest area, sleeves, prints, logos, trims, texture, hem, labels, and drape must be clearly visible and accurate.

Background: seamless pale cool-grey studio, soft diffused catalog lighting, gentle shadows.

Output: vertical 4:5 hyper-realistic catalog image."""


_BACK_MID = """Create a hyper-realistic premium e-commerce catalog photograph.

Inputs:
- {FACE_IMAGE_NUMBER}: selected model identity reference
- {FIT_IMAGE_NUMBER}: selected fit/body reference
- {GARMENT_IMAGE_NUMBERS}: uploaded garment reference images

Analyze all uploaded garment images as the single source of truth, especially any back-view images. Preserve the exact back design, colors, paneling, prints, graphics, logos, text, labels, trims, stitching, neckline, sleeves, hem, fabric texture, and construction.

Do not invent, simplify, stylize, mirror, rotate, remove, resize, or relocate any garment detail.

Use the same model identity from {FACE_IMAGE_NUMBER}. Even if the face is hidden, preserve body type, hairstyle, skin tone, and character consistency.

Use the selected fit reference from {FIT_IMAGE_NUMBER}. Apply fit: {FIT_TYPE}.

Style the model in {BOTTOM_WEAR}. Keep this exact bottom-wear: same colour, same type, regular fit, clean and premium, secondary to the garment. Do not change or restyle the bottoms.

Shot type: back mid-close. The model faces away from the camera. Crop from head/neck to hips or upper thigh. The back of the garment must be clearly visible and accurate, including back prints, graphics, paneling, sleeve shape, shoulder drop, fabric drape, and hem.

Background: seamless pale cool-grey studio, soft diffused catalog lighting, gentle shadows.

Output: vertical 4:5 hyper-realistic catalog image."""


_SIDE_FULL = """Create a hyper-realistic premium e-commerce catalog photograph.

Inputs:
- {FACE_IMAGE_NUMBER}: selected model face reference
- {FIT_IMAGE_NUMBER}: selected fit/body reference
- {GARMENT_IMAGE_NUMBERS}: uploaded garment reference images

Analyze all uploaded garment images as the single source of truth. Preserve every visible garment detail exactly on the visible side: colors, panels, sleeve construction, collar, seams, side graphics, front/back graphic edges, labels, texture, fit, and drape.

Do not invent, simplify, stylize, mirror, rotate, remove, resize, or relocate garment details.

Use the selected model face from {FACE_IMAGE_NUMBER}. Preserve identity, hairstyle, skin tone, grooming, and neutral expression.

Use the selected fit reference from {FIT_IMAGE_NUMBER}. Apply fit: {FIT_TYPE}.

Style the model in {BOTTOM_WEAR}. Keep this exact bottom-wear: same colour, same type, regular fit, clean and premium, secondary to the garment. Do not change or restyle the bottoms.

Shot type: side profile full body. Full body visible from head to shoes. The model stands in clean side profile. Show garment length, shoulder drop, sleeve width, body volume, side seam, hem fall, and side drape accurately.

Background: seamless pale cool-grey studio wall and grey floor, soft diffused catalog lighting, gentle shadows.

Output: vertical 4:5 hyper-realistic catalog image."""


_GARMENT_FRONT = """Create a hyper-realistic premium e-commerce garment-only catalog photograph.

Inputs:
- {FIT_IMAGE_NUMBER}: selected fit reference
- {GARMENT_IMAGE_NUMBERS}: uploaded garment reference images

No human body, no face, no mannequin, no hanger unless absolutely necessary.

Analyze all uploaded garment images as the single source of truth, especially front-view and detail close-up images. Recreate the front of the garment exactly.

Preserve exact garment silhouette, fit, colors, color-blocking, panel shapes, prints, graphics, logos, text, badges, labels, patches, collar, neckline, sleeves, seams, stitching, hem, fabric texture, fabric weight, wrinkles, and construction.

Do not invent, simplify, stylize, mirror, rotate, remove, resize, or relocate any garment detail.

Use selected fit: {FIT_TYPE}. Represent the garment shape according to the selected fit while preserving real garment proportions.

Shot type: garment-only front product shot. The garment is front-facing, centered, fully visible, naturally hanging or invisibly supported, with realistic fabric folds.

Background: seamless pale cool-grey catalog background, soft diffused lighting, subtle natural shadow.

Iron out all the wrinkles from the fabric and let the fabric have natural folds wherever necessary.

Output: vertical 4:5 hyper-realistic product image."""


_GARMENT_BACK = """Create a hyper-realistic premium e-commerce garment-only catalog photograph.

Inputs:
- {FIT_IMAGE_NUMBER}: selected fit reference
- {GARMENT_IMAGE_NUMBERS}: uploaded garment reference images

No human body, no face, no mannequin, no hanger unless absolutely necessary.

Analyze all uploaded garment images as the single source of truth, especially back-view and detail close-up images. Recreate the back of the garment exactly.

Preserve exact garment silhouette, fit, colors, color-blocking, panel shapes, prints, graphics, logos, text, badges, labels, patches, collar, rear neckline, sleeves, seams, stitching, hem, fabric texture, fabric weight, wrinkles, and construction.

Do not invent, simplify, stylize, mirror, rotate, remove, resize, or relocate any garment detail.

Use selected fit: {FIT_TYPE}. Represent the garment back shape according to the selected fit while preserving real garment proportions.

Shot type: garment-only back product shot. The garment is back-facing, centered, fully visible, naturally hanging or invisibly supported, with realistic fabric folds.

Background: seamless pale cool-grey catalog background, soft diffused lighting, subtle natural shadow.

Iron out all the wrinkles from the fabric and let the fabric have natural folds wherever necessary.

Output: vertical 4:5 hyper-realistic product image."""


def shot_front_full(fit):    return _fill(_FRONT_FULL, fit)
def shot_front_mid(fit):     return _fill(_FRONT_MID, fit)
def shot_back_mid(fit):      return _fill(_BACK_MID, fit)
def shot_side_full(fit):     return _fill(_SIDE_FULL, fit)
def shot_garment_front(fit): return _fill(_GARMENT_FRONT, fit)
def shot_garment_back(fit):  return _fill(_GARMENT_BACK, fit)


# Six independent catalog shots. kind: 'model' = person + garment, 'garment' = garment only.
SHOTS = [
    {"key": "Front", "kind": "model", "side": "front", "build": shot_front_full},
    {"key": "Front close", "kind": "model", "side": "front", "build": shot_front_mid},
    {"key": "Back", "kind": "model", "side": "back", "build": shot_back_mid},
    {"key": "Side", "kind": "model", "side": "front", "build": shot_side_full},
    {"key": "Tee front", "kind": "garment", "side": "front", "build": shot_garment_front},
    {"key": "Tee back", "kind": "garment", "side": "back", "build": shot_garment_back},
]
POSES = [(s["key"], "Shot") for s in SHOTS]
FRAME_VARIANTS = [
    dict(crop=(0.00, 0.00, 1.00, 1.00), flip=False, bright=1.00),
    dict(crop=(0.10, 0.02, 0.92, 0.98), flip=True,  bright=1.02),
    dict(crop=(0.08, 0.02, 0.90, 0.98), flip=False, bright=1.02),
    dict(crop=(0.14, 0.04, 0.96, 0.96), flip=False, bright=0.99),
    dict(crop=(0.06, 0.10, 0.94, 1.00), flip=True,  bright=0.97),
    dict(crop=(0.12, 0.06, 0.94, 0.98), flip=False, bright=1.01),
]


def render_frames(sources, out_dir):
    """Build the 5 lookbook frames from one or more source PIL images."""
    os.makedirs(out_dir, exist_ok=True)
    frames = []
    for i, ((pose, label), v) in enumerate(zip(POSES, FRAME_VARIANTS)):
        base = sources[i % len(sources)]
        w, h = base.size
        c = v["crop"]
        box = (int(c[0] * w), int(c[1] * h), int(c[2] * w), int(c[3] * h))
        f = base.crop(box)
        if v["flip"]:
            f = f.transpose(Image.FLIP_LEFT_RIGHT)
        if v["bright"] != 1.0:
            f = ImageEnhance.Brightness(f).enhance(v["bright"])
        f = f.convert("RGB").resize((720, 960))
        fn = f"look_{i+1}.jpg"
        f.save(os.path.join(out_dir, fn), quality=88)
        frames.append({"index": i + 1, "pose": pose, "label": label, "file": fn})
    return frames


# ---- CPU compositor: places the garment onto the person (no API, no GPU) ----

def _corner_bg(arr):
    h, w = arr.shape[:2]
    s = max(4, min(h, w) // 20)
    c = np.concatenate([
        arr[:s, :s].reshape(-1, 3), arr[:s, -s:].reshape(-1, 3),
        arr[-s:, :s].reshape(-1, 3), arr[-s:, -s:].reshape(-1, 3),
    ])
    return c.mean(0)


def _fg_mask(arr, tol=38):
    bg = _corner_bg(arr.astype(float))
    dist = np.sqrt(((arr.astype(float) - bg) ** 2).sum(2))
    return dist > tol


def _bbox(mask):
    ys, xs = np.where(mask)
    if len(xs) < 50:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def compose_tryon(person_path, garment_path):
    """Cut the garment from its background and alpha-composite it onto the
    person's estimated torso. Heuristic (no ML), good enough for a real MVP."""
    person = _safe_open(person_path)
    pa = np.array(person)
    pw, ph = person.size

    bb = _bbox(_fg_mask(pa)) or (int(pw * .2), int(ph * .08), int(pw * .8), int(ph * .96))
    bx0, by0, bx1, by1 = bb
    bodyW, bodyH = bx1 - bx0, by1 - by0

    # torso region of the body box
    tx0 = bx0 + int(bodyW * 0.10)
    tx1 = bx1 - int(bodyW * 0.10)
    ty0 = by0 + int(bodyH * 0.20)
    torsoW = max(1, tx1 - tx0)

    # garment cutout
    garment = _safe_open(garment_path)
    ga = np.array(garment)
    gmask = _fg_mask(ga)
    gbb = _bbox(gmask) or (0, 0, garment.size[0] - 1, garment.size[1] - 1)
    gx0, gy0, gx1, gy1 = gbb
    alpha = Image.fromarray((gmask * 255).astype("uint8")).filter(ImageFilter.GaussianBlur(1.2))
    grgba = garment.convert("RGBA")
    grgba.putalpha(alpha)
    gcrop = grgba.crop((gx0, gy0, gx1 + 1, gy1 + 1))

    scale = torsoW / gcrop.width
    nw = max(1, int(gcrop.width * scale))
    nh = max(1, int(gcrop.height * scale))
    gcrop = gcrop.resize((nw, nh))

    out = person.convert("RGBA")
    px = max(0, tx0 + (torsoW - nw) // 2)
    py = max(0, ty0)
    out.alpha_composite(gcrop, (px, py))
    return out.convert("RGB")


def _data_uri(path):
    mime, _ = mimetypes.guess_type(path)
    mime = mime or "image/jpeg"
    with open(path, "rb") as fh:
        return f"data:{mime};base64," + base64.b64encode(fh.read()).decode()


def _decode(u, client=None):
    if u.startswith("data:"):
        return Image.open(BytesIO(base64.b64decode(u.split(",", 1)[1]))).convert("RGB")
    return None  # caller handles URL download


class LocalCompositeProvider:
    name = "local-composite"

    async def generate(self, person_path, garment_path, out_dir, build):
        if garment_path:
            src = compose_tryon(person_path, garment_path)
        else:
            src = _safe_open(person_path)
        return render_frames([src], out_dir)


class SelfHostedProvider:
    """Calls your own GPU try-on server (tryon-server/) at TRYON_URL. No fee."""
    name = "self-hosted"

    def __init__(self, url, client=None, poll_seconds=2, max_polls=60):
        self.url = url.rstrip("/")
        self._client = client
        self.poll_seconds = poll_seconds
        self.max_polls = max_polls

    async def generate(self, person_path, garment_path, out_dir, build):
        if not garment_path:
            raise RuntimeError("self-hosted try-on requires a garment image")
        own = self._client is None
        client = self._client or httpx.AsyncClient(timeout=120)
        try:
            payload = {
                "model_image": _data_uri(person_path),
                "garment_image": _data_uri(garment_path),
                "num_samples": 4,
            }
            r = await client.post(f"{self.url}/tryon", json=payload)
            r.raise_for_status()
            data = r.json()
            outputs = data.get("output") or []
            if not outputs:
                raise RuntimeError("self-hosted server returned no output")
            imgs = []
            for u in outputs:
                img = _decode(u)
                if img is None:
                    dr = await client.get(u)
                    dr.raise_for_status()
                    img = Image.open(BytesIO(dr.content)).convert("RGB")
                imgs.append(img)
            return render_frames(imgs, out_dir)
        finally:
            if own:
                await client.aclose()


class MockProvider:
    name = "mock"

    async def generate(self, person_path, garment_path, out_dir, build):
        return render_frames([_safe_open(person_path)], out_dir)


class FashnProvider:
    name = "fashn"

    def __init__(self, key, client=None, mode=None, poll_seconds=2, max_polls=45):
        self.key = key
        self._client = client
        self.mode = mode or os.getenv("FASHN_MODE", "balanced")
        self.poll_seconds = poll_seconds
        self.max_polls = max_polls

    def _headers(self):
        return {"Authorization": f"Bearer {self.key}", "Content-Type": "application/json"}

    async def generate(self, person_path, garment_path, out_dir, build):
        if not garment_path:
            raise RuntimeError("FASHN try-on requires a garment image")
        own = self._client is None
        client = self._client or httpx.AsyncClient(timeout=60)
        try:
            payload = {"model_name": "tryon-v1.6", "inputs": {
                "model_image": _data_uri(person_path),
                "garment_image": _data_uri(garment_path),
                "category": "auto", "mode": self.mode,
                "num_samples": 4, "output_format": "jpeg"}}
            r = await client.post(f"{FASHN_BASE}/run", headers=self._headers(), json=payload)
            r.raise_for_status()
            pid = r.json()["id"]
            outputs = None
            for _ in range(self.max_polls):
                s = await client.get(f"{FASHN_BASE}/status/{pid}", headers=self._headers())
                s.raise_for_status()
                data = s.json()
                st = data.get("status")
                if st == "completed":
                    outputs = data.get("output") or []
                    break
                if st in ("failed", "error", "canceled"):
                    raise RuntimeError(f"FASHN job failed: {data.get('error')}")
                await asyncio.sleep(self.poll_seconds)
            if not outputs:
                raise RuntimeError("FASHN job timed out")
            imgs = []
            for u in outputs:
                img = _decode(u)
                if img is None:
                    dr = await client.get(u)
                    dr.raise_for_status()
                    img = Image.open(BytesIO(dr.content)).convert("RGB")
                imgs.append(img)
            return render_frames(imgs, out_dir)
        finally:
            if own:
                await client.aclose()


class OpenAIProvider:
    """Outfit change via OpenAI's image edit API (gpt-image-1.5 / gpt-image-2).
    Sends person + garment + a try-on prompt; returns the edited image."""
    name = "openai"

    PROMPT = (
        "Ultra-realistic, photorealistic virtual try-on. The first image is the "
        "PERSON. The second image is the GARMENT. Dress the person in that exact "
        "garment.\n\n"
        "ULTRA-REALISTIC QUALITY: This MUST look like a real, unretouched photograph "
        "of a real human, shot on a professional full-frame DSLR with a 50mm lens at "
        "f/2.8 under soft studio softbox lighting. Include true-to-life detail: natural "
        "skin with visible pores, fine texture, subtle blemishes and realistic "
        "subsurface scattering; individual flyaway hair strands; catchlights in the "
        "eyes; realistic fabric weave, stitching, folds and micro-wrinkles; accurate "
        "soft shadows, natural colour and slight natural asymmetry. AVOID AT ALL COSTS: "
        "3D render, CGI, video-game or metahuman avatar, illustration, digital "
        "painting, airbrushed or plastic/waxy skin, over-smoothed AI-art look, doll, "
        "mannequin or wax-figure appearance. The result must be indistinguishable from "
        "a genuine studio photograph of a real person.\n\n"
        "KEEP UNCHANGED, matching the first image precisely: the person's face and "
        "facial features, skin tone, hairstyle, body shape and proportions, pose and "
        "stance, hands and fingers, and the camera angle and framing. The output must "
        "be recognisably the same person.\n\n"
        "BACKGROUND: Place the subject on a clean, bright, seamless studio background "
        "in soft neutral white, exactly like a high-end Zara e-commerce model shoot \u2014 "
        "a smooth near-white backdrop with only a very subtle light grey gradient, "
        "evenly and softly lit, minimal and premium. Add a soft, natural floor shadow "
        "beneath the feet for grounding. Keep it clean, seamless and uncluttered; "
        "remove any original location, scenery or props. No strong colour cast.\n\n"
        "FRAMING: Show the complete figure from the top of the head to the feet, "
        "large and centred, filling most of the frame so the body spans roughly 90% "
        "of the image height. Leave only a small, even margin above the head and below "
        "the feet. Do not leave large empty space around the person.\n\n"
        "REPLACE only the clothing on the matching part of the body. If the garment "
        "is a top, swap the upper-body clothing and keep the existing trousers/skirt, "
        "shoes and accessories. If it is a dress or full outfit, replace the whole "
        "outfit. Do not add or remove accessories that are not part of the garment.\n\n"
        "REPRODUCE THE GARMENT'S colour, print, pattern, logo or graphic, fabric "
        "texture and sheen, neckline and collar style exactly as in the second image. "
        "Do not recolour, simplify or invent design details that are not in the garment "
        "image. IMPORTANT: do NOT copy the garment's silhouette, looseness, sleeve width "
        "or body width from the product photo \u2014 the overall fit and silhouette must "
        "instead follow the FIT instruction below.\n\n"
        "Make it look real: drape the fabric naturally with correct folds, wrinkles "
        "and fit to this body, add a realistic soft contact shadow, and use clean even "
        "studio lighting on the clean white studio backdrop. Where the arms cross in "
        "front of the torso the garment sits behind them. No text overlays, no "
        "watermark, no extra clothing, exactly one person. Output a clean, "
        "high-resolution, ultra-realistic full-body fashion catalogue photograph on a "
        "clean Zara-style near-white studio background."
    )

    def __init__(self, key, client=None, model=None, size=None, n=None, prompt=None):
        self.key = key
        self._client = client
        self.model = model or os.getenv("OPENAI_IMAGE_MODEL", "gpt-image-1.5")
        self.size = size or os.getenv("OPENAI_IMAGE_SIZE", "1024x1536")
        self.n = int(n or os.getenv("OPENAI_N", "1"))
        self.prompt = prompt or os.getenv("OPENAI_PROMPT") or self.PROMPT
        self.quality = os.getenv("OPENAI_QUALITY", "high")
        self.input_fidelity = os.getenv("OPENAI_INPUT_FIDELITY", "high")

    async def generate(self, person_path, garment_path, out_dir, build, pose_ref_path=None, fit=None, garment_back_path=None, garment_paths=None, fit_ref_path=None, pipeline="twophase"):
        if not garment_path and not garment_paths:
            raise RuntimeError("OpenAI try-on requires a garment image")
        own = self._client is None
        client = self._client or httpx.AsyncClient(timeout=240)
        os.makedirs(out_dir, exist_ok=True)
        fit_key = (fit or "regular").lower()

        def readf(path, label):
            mime, _ = mimetypes.guess_type(path)
            ext = (mime or "image/png").split("/")[-1]
            with open(path, "rb") as fh:
                return (f"{label}.{ext}", fh.read(), mime or "image/png")
        pers = readf(person_path, "person") if person_path else None
        fit_ref = readf(fit_ref_path, "fit_ref") if fit_ref_path else None
        # Resolve the garment image set (front first), capped at 5.
        if garment_paths:
            gpaths = [p for p in garment_paths if p][:5]
        elif garment_back_path:
            gpaths = [garment_path, garment_back_path]
        else:
            gpaths = [garment_path]
        garm_files = [readf(p, f"garment_{i}") for i, p in enumerate(gpaths) if p]

        async def attempt(files, prompt):
            data = {"model": self.model, "prompt": prompt,
                    "size": self.size, "n": "1", "quality": self.quality,
                    "input_fidelity": self.input_fidelity}
            sem = _get_img_sem()
            last = None
            for tryno in range(4):  # 1 try + 3 retries on transient errors
                async with sem:  # global concurrency cap (the task runner)
                    r = await client.post(
                        f"{OPENAI_BASE}/images/edits",
                        headers={"Authorization": f"Bearer {self.key}"},
                        data=data, files=files,
                    )
                if r.status_code >= 400:
                    try:
                        msg = r.json().get("error", {}).get("message") or r.text
                    except Exception:
                        msg = r.text
                    # 429 (rate limit) and 5xx are transient -> back off and retry
                    if r.status_code == 429 or r.status_code >= 500:
                        last = RuntimeError(f"OpenAI {r.status_code}: {str(msg)[:200]}")
                        await asyncio.sleep(min(2 ** tryno, 8))
                        continue
                    raise RuntimeError(f"OpenAI {r.status_code}: {str(msg)[:300]}")
                out = r.json().get("data") or []
                for d in out:
                    if d.get("b64_json"):
                        return Image.open(BytesIO(base64.b64decode(d["b64_json"]))).convert("RGB")
                    if d.get("url"):
                        dr = await client.get(d["url"])
                        dr.raise_for_status()
                        return Image.open(BytesIO(dr.content)).convert("RGB")
                last = RuntimeError("OpenAI returned no image")
                await asyncio.sleep(min(2 ** tryno, 8))
            raise last or RuntimeError("OpenAI returned no image")

        # Tell the model which reference image is which side, so it does not stamp
        # the back print onto the front (front may be plain). Built per ref set.
        def _garment_map(n):
            roles = []
            if n >= 1:
                roles.append("the FIRST garment image is the FRONT of the garment")
            if n >= 2:
                roles.append("the SECOND garment image is the BACK of the garment")
            if n >= 3:
                roles.append(f"the remaining {n - 2} garment image(s) are detail close-ups")
            return ("Garment reference mapping (in order): " + "; ".join(roles) + ". "
                    "Front and back can be completely different; treat them independently.")
        front_inst = (
            "This shot shows the FRONT of the garment. Reproduce the front exactly as the "
            "FRONT garment image. The front may be plain: if the front garment image has no "
            "print, logo or graphic, keep the front completely plain. Never copy the back "
            "print, graphic or text onto the front.")
        back_inst = (
            "This shot shows the BACK of the garment. Reproduce the back exactly as the BACK "
            "garment image. The back may be plain: if the back garment image has no print, logo, "
            "graphic or text, keep the back completely plain. If it does have a print, reproduce "
            "it exactly as shown in the same position and size. Never copy the front graphic onto "
            "the back.")
        noinvent = (
            "DO NOT invent, add, imagine or hallucinate any logo, brand mark, slogan, word, "
            "letter, number, flower, symbol, badge or graphic that is not clearly visible in the "
            "uploaded garment photos. Reproduce ONLY what is actually printed on the real garment. "
            "If the garment is plain, it MUST stay plain with no added text or artwork anywhere.")
        fall = (
            "Present the garment freshly steamed and pressed for a premium catalog: clean, "
            "crisp and smooth with no creases, crumples or messy wrinkles, even if the "
            "reference photos show it wrinkled, folded or laid flat. Smooth out all creasing "
            "while keeping the exact design, colour, print, graphics, seams, construction and "
            "fit. Keep only the natural soft drape of a neatly presented, ironed product, with "
            "ultra-realistic fabric texture and lighting.")

        async def audit_shot(gen_img, refs, side):
            """Vision QC: does the generated garment's print/logos/emblems match the
            reference set in content AND panel placement? Sees ALL uploaded garment
            references (front, back, detail) for accurate panel judgement. Returns
            (ok, reason). Any error -> (True, "") so the auditor can never block."""
            try:
                buf = BytesIO()
                gen_img.convert("RGB").save(buf, format="JPEG", quality=90)
                gen_b64 = base64.b64encode(buf.getvalue()).decode()
                instr = (
                    "You are a strict QC auditor for an e-commerce fashion catalog. You are given "
                    "ALL reference photos of the real garment (front, back and any detail close-ups) "
                    "followed by ONE generated catalog image showing the " + side + " of the garment. "
                    "Use the reference photos together to understand exactly which fabric panel and "
                    "color each design element sits on. Check ONLY the print and where it sits; ignore "
                    "the model, body, pose, background, lighting and fabric wrinkles:\n"
                    "1) Every logo, printed graphic, text or emblem that belongs on the " + side + " "
                    "must appear in the generated image with the SAME wording/artwork, SAME size and "
                    "SAME position.\n"
                    "2) PANEL & COLOR-REGION CHECK (most important): every mark must sit on the SAME "
                    "fabric panel and SAME color region as in the references. If a mark belongs on a "
                    "sleeve, a side panel, or a contrast-color panel (e.g. a ball emblem on an orange "
                    "side panel), it MUST be on that exact panel and color. A mark that has moved onto "
                    "the main body, onto a different color, or off its panel is a FAIL - even if the "
                    "shape and rough height look right.\n"
                    "3) Check SMALL and SECONDARY marks too: chest logos, sleeve or side-panel emblems, "
                    "small icons, numbers, badges and hem tags. A missing, faint, blurred, moved or "
                    "wrong-panel small mark is a FAIL.\n"
                    "4) The generated image must NOT ADD any logo, text, slogan, symbol or graphic that "
                    "is not present in the references. A plain area must stay plain.\n"
                    "5) No graphic from the other side has bled onto this side.\n"
                    "If the relevant area is plain in the references and plain in the generated image, "
                    "that is PASS - do NOT fail for a missing print when there is none.\n"
                    'Respond with STRICT JSON only: {"verdict":"PASS","reason":""} or '
                    '{"verdict":"FAIL","reason":"<=18 words: name the mark, where it IS, where it SHOULD be"}.')
                content = [{"type": "text", "text": instr}]
                role = ["FRONT reference", "BACK reference"]
                for i, ref in enumerate(refs):
                    label = role[i] if i < 2 else f"DETAIL reference {i - 1}"
                    rb64 = base64.b64encode(ref[1]).decode()
                    rmime = ref[2] or "image/png"
                    content.append({"type": "text", "text": label + ":"})
                    content.append({"type": "image_url", "image_url": {"url": f"data:{rmime};base64,{rb64}"}})
                content.append({"type": "text", "text": f"GENERATED output to check (this is the {side}):"})
                content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{gen_b64}"}})
                async with _get_img_sem():
                    r = await client.post(
                        f"{OPENAI_BASE}/chat/completions",
                        headers={"Authorization": f"Bearer {self.key}"},
                        json={"model": OPENAI_AUDIT_MODEL, "temperature": 0,
                              "max_tokens": 140,
                              "messages": [{"role": "user", "content": content}]},
                    )
                if r.status_code >= 400:
                    return True, ""
                txt = (r.json().get("choices") or [{}])[0].get("message", {}).get("content", "") or ""
                m = txt[txt.find("{"): txt.rfind("}") + 1] if "{" in txt else ""
                import json as _json
                v = _json.loads(m) if m else {}
                ok = str(v.get("verdict", "PASS")).upper() != "FAIL"
                return ok, str(v.get("reason", ""))[:160]
            except Exception:
                return True, ""

        def correction(side, reason):
            return (
                "\n\nCRITICAL CORRECTION. A previous render did not match the reference"
                + (": " + reason if reason else "") + ". Reproduce the " + side + " of the garment "
                "EXACTLY as in the reference garment image and NOTHING ELSE.\n"
                "PANEL & COLOR PLACEMENT IS CRITICAL: every logo, emblem or graphic must sit on the "
                "SAME fabric panel and SAME color region as in the reference. If a mark belongs on a "
                "sleeve, a side panel, or a contrast-color panel (for example a ball emblem on an "
                "orange side panel), render it ON that exact panel and color - never on the main body "
                "and never on a different color. Keep the main body completely clean wherever the "
                "reference body is clean; if a side-panel mark would barely show from this angle, "
                "leave the body clean rather than moving the mark onto it.\n"
                "If the reference " + side + " is plain, keep it plain and REMOVE any logo, text, "
                "symbol or graphic that is not in the reference. If the reference has a print, match "
                "its exact wording, artwork, size, panel and position. Render small and secondary "
                "marks (chest logos, sleeve and side-panel emblems, badges, tags) crisply in their "
                "exact location. Do not move, duplicate, mirror, invent or relocate any graphic.")

        # Single stylist-chosen bottom, shared by all 4 model shots (filled below).
        bottom_box = {"v": BOTTOM_FALLBACK}

        async def choose_bottom():
            """Vision stylist: look at the uploaded garment ONCE and return a single
            bottom-wear phrase (colour + type + fit). Identical phrase is then used on
            every model shot so the pants never change between shots. Falls back to a
            fixed phrase on any error so all 6 shots still match."""
            if not OPENAI_STYLIST or not garm_files:
                return BOTTOM_FALLBACK
            try:
                instr = (
                    "You are a senior fashion stylist building an e-commerce catalog. Look at the "
                    "uploaded TOP-WEAR garment image(s) and choose ONE bottom-wear to pair with it for "
                    "a male model, using colour theory:\n"
                    "- Navy, blue, black, charcoal, grey or dark muted tops: warm neutral bottoms "
                    "(beige, stone, sand, taupe, cream or light khaki trousers/chinos), OR a clean "
                    "mid/dark denim - pick the single best one.\n"
                    "- White, cream or light tops: mid or darker neutrals (grey, charcoal, olive "
                    "trousers, or mid-blue denim).\n"
                    "- Bright or saturated tops: muted neutral bottoms (grey, beige or black) so the "
                    "top stays the hero.\n"
                    "Pick exactly ONE specific, premium, regular-fit option. Be concrete about colour "
                    "and type (e.g. 'warm beige regular-fit cotton chinos' or 'clean mid-indigo "
                    "regular-fit denim jeans'). Avoid prints or loud colours on the bottoms.\n"
                    'Respond with STRICT JSON only: {"bottom":"<short phrase, 3-7 words>"}.')
                content = [{"type": "text", "text": instr}]
                role = ["FRONT of garment", "BACK of garment"]
                for i, ref in enumerate(garm_files):
                    label = role[i] if i < 2 else f"detail {i - 1}"
                    rb64 = base64.b64encode(ref[1]).decode()
                    rmime = ref[2] or "image/png"
                    content.append({"type": "text", "text": label + ":"})
                    content.append({"type": "image_url", "image_url": {"url": f"data:{rmime};base64,{rb64}"}})
                async with _get_img_sem():
                    r = await client.post(
                        f"{OPENAI_BASE}/chat/completions",
                        headers={"Authorization": f"Bearer {self.key}"},
                        json={"model": OPENAI_STYLIST_MODEL, "temperature": 0,
                              "max_tokens": 60,
                              "messages": [{"role": "user", "content": content}]},
                    )
                if r.status_code >= 400:
                    return BOTTOM_FALLBACK
                txt = (r.json().get("choices") or [{}])[0].get("message", {}).get("content", "") or ""
                m = txt[txt.find("{"): txt.rfind("}") + 1] if "{" in txt else ""
                import json as _json
                v = _json.loads(m) if m else {}
                phrase = str(v.get("bottom", "")).strip().strip(".")
                return phrase or BOTTOM_FALLBACK
            except Exception:
                return BOTTOM_FALLBACK

        async def one(shot, ref_files):
            # ref_files = list of (filename, bytes, mime) used BOTH as the garment
            # image inputs and as the auditor's reference for this shot.
            base = shot["build"](fit_key).replace("{BOTTOM_WEAR}", bottom_box["v"])
            side = shot.get("side", "front")
            side_inst = front_inst if side == "front" else back_inst
            garment_map = _garment_map(len(ref_files))
            # User prompt is the source of truth; append only input clarification
            # (which photo is which side) + the front/back guard + a quality tail.
            prompt = (base + "\n\n" + garment_map + "\n\n" + side_inst
                      + "\n\nNo noise, clean background, crisp realistic image output.")
            garments = [("image[]", g) for g in ref_files]
            files = []
            if shot["kind"] != "garment" and pers is not None:
                files.append(("image[]", pers))
            files += garments
            img = await attempt(files, prompt)
            # Auditor layer: only re-prompt if the print check FAILS. The auditor
            # sees the full reference set so it can judge correct panel placement.
            if OPENAI_AUDIT and ref_files:
                for _ in range(max(0, OPENAI_AUDIT_RETRIES)):
                    ok, reason = await audit_shot(img, ref_files, side)
                    if ok:
                        break
                    try:
                        img = await attempt(files, prompt + correction(side, reason))
                    except Exception:
                        break
            return img

        def _pil_to_ref(im, name):
            b = BytesIO()
            im.convert("RGB").save(b, format="JPEG", quality=92)
            return (f"{name}.jpg", b.getvalue(), "image/jpeg")

        try:
            # Stylist pre-pass: pick ONE bottom-wear from the garment, shared by all shots.
            bottom_box["v"] = await choose_bottom()

            results = [None] * len(SHOTS)
            idx_g = [i for i, s in enumerate(SHOTS) if s["kind"] == "garment"]
            idx_m = [i for i, s in enumerate(SHOTS) if s["kind"] != "garment"]

            if (pipeline or "twophase").lower() == "sequential":
                # ---- LOGIC 1 (ORIGINAL) — all 6 shots in order 1..6, each shot
                # referencing the ORIGINAL uploaded garment photos. No clean-ref step.
                for i, shot in enumerate(SHOTS):
                    try:
                        results[i] = await one(shot, garm_files)
                    except Exception as e:
                        results[i] = e
            else:
                # ---- LOGIC 2 (TWO-PHASE) — garment-only shots (5 & 6) first, then
                # the 4 model shots reference the CLEAN rendered garment images.
                # PHASE 1 — make the garment-only shots (5 & 6) first, from the uploads.
                g_res = await asyncio.gather(*[one(SHOTS[i], garm_files) for i in idx_g],
                                             return_exceptions=True)
                for k, i in enumerate(idx_g):
                    results[i] = g_res[k]

                # Build a CLEAN reference set from those garment-only outputs, and use
                # it (instead of the wrinkled uploads) to make the 4 model shots.
                clean = {}
                for i in idx_g:
                    r = results[i]
                    if not isinstance(r, Exception) and r is not None:
                        clean[SHOTS[i].get("side", "front")] = r
                ref_set = []
                if "front" in clean:
                    ref_set.append(_pil_to_ref(clean["front"], "clean_front"))
                if "back" in clean:
                    ref_set.append(_pil_to_ref(clean["back"], "clean_back"))
                if not ref_set:                      # garment-only failed -> fall back
                    ref_set = garm_files

                # PHASE 2 — model shots reference the clean garment images.
                m_res = await asyncio.gather(*[one(SHOTS[i], ref_set) for i in idx_m],
                                             return_exceptions=True)
                for k, i in enumerate(idx_m):
                    results[i] = m_res[k]

            successes = [r for r in results if not isinstance(r, Exception) and r is not None]
            if not successes:
                first = next((r for r in results if isinstance(r, Exception)), None)
                raise first if first else RuntimeError("OpenAI returned no image")
            main = successes[0]

            frames = []
            for i, res in enumerate(results):
                img = res if (not isinstance(res, Exception) and res is not None) else main
                fn = f"look_{i+1}.jpg"
                img.convert("RGB").save(os.path.join(out_dir, fn), quality=92)
                frames.append({"index": i + 1, "pose": SHOTS[i]["key"],
                               "label": SHOTS[i]["key"], "file": fn})
            return frames
        finally:
            if own:
                await client.aclose()


def get_provider():
    if os.getenv("TRYON_URL"):
        return SelfHostedProvider(os.getenv("TRYON_URL"))
    if os.getenv("OPENAI_API_KEY"):
        return OpenAIProvider(os.getenv("OPENAI_API_KEY"))
    if os.getenv("FASHN_API_KEY"):
        return FashnProvider(os.getenv("FASHN_API_KEY"))
    return LocalCompositeProvider()
