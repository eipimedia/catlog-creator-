"""
Exercises the REAL FashnProvider code (submit -> poll -> download -> frame)
against a simulated FASHN server using httpx.MockTransport. This proves the
integration logic is correct without needing an API key or internet.

When you set a real FASHN_API_KEY and run on a machine with network access,
the exact same code talks to https://api.fashn.ai instead of this mock.
"""
import os
import base64
import asyncio
from io import BytesIO

import httpx
from PIL import Image, ImageDraw

from providers import FashnProvider

HERE = os.path.dirname(os.path.abspath(__file__))


def sample(path, label, bg):
    im = Image.new("RGB", (720, 960), bg)
    d = ImageDraw.Draw(im)
    d.ellipse((260, 120, 460, 320), fill=(225, 225, 220))
    d.rounded_rectangle((230, 330, 490, 760), 60, fill=(150, 165, 140))
    d.text((40, 40), label, fill=(40, 45, 38))
    im.save(path, quality=90)
    return path


def fake_tryon_b64():
    """A stand-in 'rendered try-on' the simulated FASHN returns as base64."""
    im = Image.new("RGB", (864, 1296), (210, 220, 205))
    d = ImageDraw.Draw(im)
    d.ellipse((320, 160, 544, 400), fill=(230, 228, 222))
    d.rounded_rectangle((300, 410, 564, 1000), 70, fill=(126, 142, 114))
    d.text((40, 40), "FASHN TRY-ON RESULT", fill=(30, 35, 28))
    buf = BytesIO()
    im.save(buf, format="JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def main():
    person = sample(os.path.join(HERE, "_p.jpg"), "PERSON", (238, 241, 236))
    garment = sample(os.path.join(HERE, "_g.jpg"), "GARMENT", (245, 246, 242))

    poll_count = {"n": 0}
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/run"):
            body = request.content.decode()
            seen["auth"] = request.headers.get("authorization")
            seen["has_model"] = ("model_image" in body) and ("data:image" in body)
            seen["has_garment"] = ("garment_image" in body) and (body.count("data:image") >= 2)
            seen["model_name"] = "tryon-v1.6" in body
            return httpx.Response(200, json={"id": "sim-123", "error": None})
        if "/status/" in request.url.path:
            poll_count["n"] += 1
            # pretend it's processing once, then completes (proves polling loop)
            if poll_count["n"] < 2:
                return httpx.Response(200, json={"id": "sim-123", "status": "processing", "error": None})
            return httpx.Response(200, json={
                "id": "sim-123", "status": "completed",
                "output": [fake_tryon_b64(), fake_tryon_b64()], "error": None,
            })
        return httpx.Response(404)

    async def run():
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport, base_url="https://api.fashn.ai") as client:
            prov = FashnProvider("test-key", client=client, poll_seconds=0)
            out = os.path.join(HERE, "_fashn_out")
            frames = await prov.generate(person, garment, out, build=3)
            return frames, out

    frames, out = asyncio.run(run())

    print("Simulated FASHN exchange:")
    print("  auth header sent     :", seen.get("auth"))
    print("  model_name tryon-v1.6:", seen.get("model_name"))
    print("  model_image base64   :", seen.get("has_model"))
    print("  garment_image base64 :", seen.get("has_garment"))
    print("  status polled times  :", poll_count["n"], "(processing -> completed)")
    print("Frames produced from the real try-on render:")
    ok = True
    for fr in frames:
        p = os.path.join(out, fr["file"])
        exists = os.path.exists(p)
        ok = ok and exists
        print(f"  look {fr['index']}: {fr['pose']:<14} file={fr['file']} on_disk={exists}")

    assert seen.get("auth") == "Bearer test-key"
    assert seen.get("model_name") and seen.get("has_model") and seen.get("has_garment")
    assert poll_count["n"] >= 2
    assert len(frames) == 5 and ok
    print("\nPASS: real FASHN integration code works end to end (submit, poll, "
          "download, frame). Drop in FASHN_API_KEY for the live API.\n")


if __name__ == "__main__":
    main()
