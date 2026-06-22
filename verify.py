"""Rigorous cross-check of the API: happy path, error handling, optional
garment, multiple sessions, genuine distinct image output, content-types, CORS."""
import os
import hashlib
import httpx
from PIL import Image, ImageDraw

API = "http://127.0.0.1:8000"
HERE = os.path.dirname(os.path.abspath(__file__))
passed = 0
failed = 0


def check(name, cond, detail=""):
    global passed, failed
    if cond:
        passed += 1
        print(f"  PASS  {name}  {detail}")
    else:
        failed += 1
        print(f"  FAIL  {name}  {detail}")


def make(path, label, bg):
    img = Image.new("RGB", (720, 960), bg)
    d = ImageDraw.Draw(img)
    d.ellipse((260, 120, 460, 320), fill=(225, 225, 220))
    d.rounded_rectangle((230, 330, 490, 760), 60, fill=(150, 165, 140))
    d.text((40, 40), label, fill=(40, 45, 38))
    img.save(path, quality=90)


def main():
    person = os.path.join(HERE, "_p.jpg")
    garment = os.path.join(HERE, "_g.jpg")
    make(person, "PERSON", (238, 241, 236))
    make(garment, "GARMENT", (245, 246, 242))

    with httpx.Client(base_url=API, timeout=30) as c:
        print("\n[A] HEALTH + DB BACKEND")
        h = c.get("/api/health").json()
        check("health ok", h["status"] == "ok", h["db"])
        check("db is real on-disk", "montydb" in h["db"] and "on-disk" in h["db"])

        print("\n[B] ERROR PATHS (must reject correctly, not silently pass)")
        check("missing session -> 404", c.get("/api/session/NOPE/results").status_code == 404)
        check("generate missing session -> 404", c.post("/api/session/NOPE/generate").status_code == 404)
        check("upload to missing session -> 404",
              c.post("/api/session/NOPE/photo",
                     files={"file": ("p.jpg", open(person, "rb"), "image/jpeg")}).status_code == 404)
        sid_np = c.post("/api/session", json={"model": 0, "build": 2}).json()["session_id"]
        check("generate before photo -> 400",
              c.post(f"/api/session/{sid_np}/generate").status_code == 400)

        print("\n[C] OPTIONAL GARMENT (generate with photo only, no garment)")
        check("generate w/o garment works",
              c.post(f"/api/session/{sid_np}/photo",
                     files={"file": ("p.jpg", open(person, "rb"), "image/jpeg")}).status_code == 200)
        g0 = c.post(f"/api/session/{sid_np}/generate").json()
        check("5 frames without garment", len(g0.get("frames", [])) == 5)

        print("\n[D] FULL HAPPY PATH")
        sid = c.post("/api/session", json={"model": 1, "build": 3}).json()["session_id"]
        c.post(f"/api/session/{sid}/photo", files={"file": ("p.jpg", open(person, "rb"), "image/jpeg")})
        c.post(f"/api/session/{sid}/garment", files={"file": ("g.jpg", open(garment, "rb"), "image/jpeg")})
        gen = c.post(f"/api/session/{sid}/generate").json()
        check("status complete", gen["status"] == "complete")
        check("exactly 5 frames", len(gen["frames"]) == 5)
        check("poses labelled", [f["pose"] for f in gen["frames"]] ==
              ["Front", "Left side", "Right side", "Three quarter", "Back"])

        print("\n[E] IMAGES ARE REAL + GENUINELY DISTINCT (not the same file 5x)")
        hashes, sizes = set(), set()
        for f in gen["frames"]:
            r = c.get(f["url"])
            check(f"{f['file']} served 200 jpeg",
                  r.status_code == 200 and r.headers["content-type"] == "image/jpeg",
                  f"{len(r.content)} bytes")
            hashes.add(hashlib.md5(r.content).hexdigest())
            disk = os.path.join(HERE, "data", "..", "storage", sid, "looks", f["file"])
            # actual disk path
            disk = os.path.join(HERE, "storage", sid, "looks", f["file"])
            with Image.open(disk) as im:
                sizes.add(im.size)
        check("5 distinct image files (unique hashes)", len(hashes) == 5, f"{len(hashes)} unique")
        check("all standard portrait size", sizes == {(720, 960)}, str(sizes))

        print("\n[F] READ-BACK FROM DB + MULTI-SESSION")
        res = c.get(f"/api/session/{sid}/results").json()
        check("results match generate", len(res["frames"]) == 5 and res["job_id"] == gen["job_id"])
        sessions = c.get("/api/sessions").json()
        check("multiple sessions persisted", sessions["count"] >= 2, f"{sessions['count']} sessions")
        target = [s for s in sessions["sessions"] if s["session_id"] == sid][0]
        check("session fields correct",
              target["model"] == 1 and target["build"] == 3 and target["has_person"]
              and target["has_garment"] and target["status"] == "complete")

        print("\n[G] CORS HEADER PRESENT (frontend can call it)")
        pre = c.options("/api/session",
                        headers={"Origin": "https://eipimedia.com",
                                 "Access-Control-Request-Method": "POST"})
        check("CORS allow-origin present",
              pre.headers.get("access-control-allow-origin") is not None,
              pre.headers.get("access-control-allow-origin", "missing"))

    print(f"\nRESULT: {passed} passed, {failed} failed")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
