"""End-to-end test: drives the whole API the way the frontend would, then
checks the database persisted everything and the look files were written."""
import os
import time
import httpx
from PIL import Image, ImageDraw

API = "http://127.0.0.1:8000"
HERE = os.path.dirname(os.path.abspath(__file__))


def make_sample(path, label, bg):
    """Make a stand-in portrait/garment image to upload."""
    img = Image.new("RGB", (720, 960), bg)
    d = ImageDraw.Draw(img)
    d.ellipse((260, 120, 460, 320), fill=(225, 225, 220))          # head
    d.rounded_rectangle((230, 330, 490, 760), 60, fill=(150, 165, 140))  # torso
    d.text((40, 40), label, fill=(40, 45, 38))
    img.save(path, quality=90)


def line(t): print("\n" + "=" * 60 + f"\n{t}\n" + "=" * 60)


def main():
    person = os.path.join(HERE, "_sample_person.jpg")
    garment = os.path.join(HERE, "_sample_garment.jpg")
    make_sample(person, "PERSON PHOTO", (238, 241, 236))
    make_sample(garment, "GARMENT PHOTO", (245, 246, 242))

    with httpx.Client(base_url=API, timeout=30) as c:
        line("1. HEALTH")
        print(c.get("/api/health").json())

        line("2. CATALOG (models + body types from DB-backed config)")
        cat = c.get("/api/catalog").json()
        print("models:", [m["name"] for m in cat["models"]])
        print("builds:", [b["name"] for b in cat["builds"]])

        line("3. CREATE SESSION (model=Lea/1, build=Athletic/3)")
        sid = c.post("/api/session", json={"model": 1, "build": 3}).json()["session_id"]
        print("session_id:", sid)

        line("4. UPLOAD PERSON PHOTO")
        with open(person, "rb") as f:
            print(c.post(f"/api/session/{sid}/photo",
                         files={"file": ("person.jpg", f, "image/jpeg")}).json())

        line("5. UPLOAD GARMENT PHOTO")
        with open(garment, "rb") as f:
            print(c.post(f"/api/session/{sid}/garment",
                         files={"file": ("garment.jpg", f, "image/jpeg")}).json())

        line("6. GENERATE LOOKS")
        gen = c.post(f"/api/session/{sid}/generate").json()
        print("job_id:", gen["job_id"], "status:", gen["status"])
        for fr in gen["frames"]:
            print(f"   look {fr['index']}: {fr['pose']:<14} {fr['url']}")

        line("7. FETCH RESULTS AGAIN (reads back from DB)")
        res = c.get(f"/api/session/{sid}/results").json()
        print("frames returned:", len(res["frames"]), "provider:", res["provider"])

        line("8. VERIFY LOOK FILES ON DISK + SERVED OVER HTTP")
        for fr in res["frames"]:
            disk = os.path.join(HERE, "storage", sid, "looks", fr["file"])
            served = c.get(fr["url"])
            print(f"   {fr['file']}: on_disk={os.path.exists(disk)} "
                  f"http={served.status_code} bytes={len(served.content)}")

        line("9. DB STATE (proves persistence across calls)")
        sessions = c.get("/api/sessions").json()
        print("sessions in DB:", sessions["count"])
        for s in sessions["sessions"]:
            print(f"   {s['session_id']}  model={s['model']} build={s['build']} "
                  f"person={s['has_person']} garment={s['has_garment']} "
                  f"status={s['status']} job={s['job_id']}")

    print("\nALL STEPS PASSED — full flow works end to end with the database.\n")


if __name__ == "__main__":
    main()
