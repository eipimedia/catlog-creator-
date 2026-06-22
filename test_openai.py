"""
Runs the REAL OpenAIProvider against a simulated OpenAI /v1/images/edits
endpoint (httpx.MockTransport) to prove the code path: sends person + garment +
prompt, decodes the returned image, frames the lookbook. No key or internet.

With a real OPENAI_API_KEY on a networked machine, the same code calls OpenAI.
"""
import os
import base64
from io import BytesIO

import httpx
from PIL import Image, ImageDraw

from providers import OpenAIProvider

HERE = os.path.dirname(os.path.abspath(__file__))


def sample(path, label, bg):
    im = Image.new("RGB", (720, 960), bg); d = ImageDraw.Draw(im)
    d.ellipse((300, 120, 420, 260), fill=(224, 206, 196))
    d.rounded_rectangle((250, 280, 470, 720), 40, fill=(150, 165, 140))
    d.text((40, 40), label, fill=(40, 45, 38)); im.save(path, quality=90); return path


def fake_edit_b64():
    im = Image.new("RGB", (1024, 1536), (208, 216, 202)); d = ImageDraw.Draw(im)
    d.ellipse((430, 220, 600, 470), fill=(228, 210, 200))
    d.rounded_rectangle((400, 480, 624, 1180), 70, fill=(200, 40, 40))
    d.text((40, 40), "OPENAI EDIT: PERSON WEARING GARMENT", fill=(30, 35, 28))
    buf = BytesIO(); im.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def main():
    person = sample(os.path.join(HERE, "_p.jpg"), "PERSON", (238, 241, 236))
    garment = sample(os.path.join(HERE, "_g.jpg"), "GARMENT", (245, 246, 242))
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/images/edits"):
            body = request.content.decode("utf-8", "ignore")
            seen["auth"] = request.headers.get("authorization")
            seen["model"] = "gpt-image" in body
            seen["two_images"] = body.count('name="image[]"') == 2
            seen["prompt"] = "virtual try-on" in body
            return httpx.Response(200, json={"data": [{"b64_json": fake_edit_b64()}]})
        return httpx.Response(404)

    import asyncio

    async def run():
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport, base_url="https://api.openai.com") as client:
            prov = OpenAIProvider("sk-test", client=client)
            out = os.path.join(HERE, "_openai_out")
            return await prov.generate(person, garment, out, build=3), out

    frames, out = asyncio.run(run())

    print("Simulated OpenAI exchange:")
    print("  auth header     :", seen.get("auth"))
    print("  gpt-image model :", seen.get("model"))
    print("  2 images sent   :", seen.get("two_images"))
    print("  try-on prompt   :", seen.get("prompt"))
    print("Frames from the edited image:")
    ok = True
    for fr in frames:
        p = os.path.join(out, fr["file"]); e = os.path.exists(p); ok = ok and e
        print(f"  look {fr['index']}: {fr['pose']:<14} {fr['file']} on_disk={e}")

    assert seen.get("auth") == "Bearer sk-test"
    assert seen.get("model") and seen.get("two_images") and seen.get("prompt")
    assert len(frames) == 5 and ok
    print("\nPASS: OpenAI image-edit try-on works end to end "
          "(person + garment + prompt -> edited image -> 5 frames). "
          "Set OPENAI_API_KEY for the live API.\n")


if __name__ == "__main__":
    main()
