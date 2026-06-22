"""Self-hosted try-on server. Same machine as your GPU (EC2 / RunPod).
The main app points at this via TRYON_URL and pays no per-image fee."""
import base64
from io import BytesIO
from fastapi import FastAPI
from pydantic import BaseModel
from PIL import Image
from model import run_tryon, USE_GPU

app = FastAPI(title="EiPi Try-On Server", version="1.0")


def _img(data_uri_or_b64):
    s = data_uri_or_b64.split(",", 1)[1] if data_uri_or_b64.startswith("data:") else data_uri_or_b64
    return Image.open(BytesIO(base64.b64decode(s))).convert("RGB")


def _b64(img):
    buf = BytesIO(); img.save(buf, format="JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


class TryOnIn(BaseModel):
    model_image: str
    garment_image: str
    num_samples: int = 1


@app.get("/health")
def health():
    return {"status": "ok", "mode": "gpu" if USE_GPU else "cpu-composite"}


@app.post("/tryon")
def tryon(req: TryOnIn):
    person = _img(req.model_image)
    garment = _img(req.garment_image)
    outs = run_tryon(person, garment, req.num_samples)
    return {"output": [_b64(o) for o in outs]}
