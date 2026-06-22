# EiPi Try-On Server (self-hosted, no API fee)

Your own try-on inference, called by the main app via `TRYON_URL`. No per-image
cost — you own the compute.

## Run

CPU composite (works anywhere, no weights, for dev/MVP):

    pip install -r requirements.txt
    TRYON_MOCK=1 uvicorn app:app --host 0.0.0.0 --port 9000

Then point the main app at it:

    TRYON_URL=http://localhost:9000 uvicorn main:app   # in ../

Docker:

    docker build -t eipi-tryon . && docker run -p 9000:9000 eipi-tryon

## GPU model (recommended for quality)

The free, open models that need no API:

- CatVTON  - lightest, <8GB VRAM, ~1024x768  -> https://github.com/Zheng-Chong/CatVTON
- IDM-VTON - higher fidelity, more VRAM       -> https://github.com/yisol/IDM-VTON
- OOTDiffusion                                 -> https://github.com/levihsu/OOTDiffusion

To enable on your EC2 / RunPod GPU box:
1. Use a CUDA base image (edit Dockerfile) and uncomment torch/diffusers in requirements.txt.
2. Clone the chosen model repo and download its weights (one time, from HuggingFace).
3. Implement `_load_gpu()` and `_gpu_infer()` in `model.py` per that repo's example.
4. Run without TRYON_MOCK. `/health` will report `mode: gpu`.

## Endpoint

POST /tryon  { model_image (b64/data-uri), garment_image, num_samples }
          -> { output: [ data:image/jpeg;base64,... ] }
GET  /health -> { status, mode }
