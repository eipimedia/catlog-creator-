"""
Try-on model for the self-hosted GPU server.

Default (no GPU / TRYON_MOCK=1): runs a CPU composite so the service boots and
the HTTP contract is testable with no weights.

GPU (recommended): plug in an open model — CatVTON is the lightest (single UNet,
<8GB VRAM, ~1024x768). Fill in `_gpu_infer` following the CatVTON repo:
    https://github.com/Zheng-Chong/CatVTON
IDM-VTON / OOTDiffusion work the same way (swap the pipeline).

No paid API, no per-image fee — you own the inference.
"""
import os
from io import BytesIO
import numpy as np
from PIL import Image, ImageFilter

USE_GPU = os.getenv("TRYON_MOCK", "0") != "1"
_pipe = None


# --- CPU composite (same heuristic as the main app; boots with no weights) ---
def _corner_bg(a):
    h, w = a.shape[:2]; s = max(4, min(h, w) // 20)
    c = np.concatenate([a[:s, :s].reshape(-1, 3), a[:s, -s:].reshape(-1, 3),
                        a[-s:, :s].reshape(-1, 3), a[-s:, -s:].reshape(-1, 3)])
    return c.mean(0)


def _mask(a, tol=38):
    return np.sqrt(((a.astype(float) - _corner_bg(a.astype(float))) ** 2).sum(2)) > tol


def _bbox(m):
    ys, xs = np.where(m)
    return None if len(xs) < 50 else (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))


def _composite(person, garment):
    pa = np.array(person); pw, ph = person.size
    bb = _bbox(_mask(pa)) or (int(pw*.2), int(ph*.08), int(pw*.8), int(ph*.96))
    bx0, by0, bx1, by1 = bb; bw, bh = bx1-bx0, by1-by0
    tx0, tx1, ty0 = bx0+int(bw*.10), bx1-int(bw*.10), by0+int(bh*.20)
    tw = max(1, tx1-tx0)
    ga = np.array(garment); gm = _mask(ga)
    gx0, gy0, gx1, gy1 = _bbox(gm) or (0, 0, garment.size[0]-1, garment.size[1]-1)
    al = Image.fromarray((gm*255).astype("uint8")).filter(ImageFilter.GaussianBlur(1.2))
    gr = garment.convert("RGBA"); gr.putalpha(al)
    gc = gr.crop((gx0, gy0, gx1+1, gy1+1))
    sc = tw/gc.width; gc = gc.resize((max(1, int(gc.width*sc)), max(1, int(gc.height*sc))))
    out = person.convert("RGBA")
    out.alpha_composite(gc, (max(0, tx0+(tw-gc.width)//2), max(0, ty0)))
    return out.convert("RGB")


def _load_gpu():
    """Load the diffusion try-on pipeline once. Fill in for your chosen model."""
    global _pipe
    if _pipe is not None:
        return _pipe
    # Example shape (CatVTON). Install per its repo, then:
    #   from catvton import CatVTONPipeline
    #   _pipe = CatVTONPipeline(base_ckpt="...", attn_ckpt="...", device="cuda")
    raise NotImplementedError(
        "Plug your GPU model here (CatVTON / IDM-VTON). See README. "
        "Until then run with TRYON_MOCK=1 to use the CPU composite.")


def _gpu_infer(person, garment, num_samples):
    pipe = _load_gpu()
    # results = pipe(person, garment, num_inference_steps=30, ...)
    # return [img for img in results]
    raise NotImplementedError


def run_tryon(person: Image.Image, garment: Image.Image, num_samples: int = 1):
    """Return a list of PIL try-on images (person wearing garment)."""
    if USE_GPU:
        try:
            return _gpu_infer(person, garment, num_samples)
        except NotImplementedError:
            pass  # fall back to composite until the GPU model is wired
    return [_composite(person, garment) for _ in range(max(1, min(num_samples, 4)))]
