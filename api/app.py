"""Inference API for FLUX 3 Image Klein Base + the mzgurdy hurdy-gurdy LoRA.

Run (repo root): source scripts/env.sh && uvicorn api.app:app --host 127.0.0.1 --port 8000
  POST /generate  {"prompt": str, "seed": int, "lora_scale": float, "steps": int, "width": int, "height": int} -> image/png
  GET  /health    -> {"status": "ok", ...}

Memory layout for a 16 GB GPU: the FP8 transformer, the VAE and the LoRA stay on the GPU; the
Qwen3-VL text encoder (8.8 GB bf16) stays in system RAM and encodes on the CPU. Text embeddings
are cached per prompt, so a repeated prompt skips the encoder. One request at a time (GPU lock).
Environment: LORA_PATH (default: the chosen checkpoint, step 1250, eval/report.md).

No content filter. For local, non-commercial demo use only; review every output before sharing it and label it as
AI-generated (FLUX Kommunity License §2.e). Binds to 127.0.0.1; do not expose it.
"""
import io, os, sys, threading, time
from collections import OrderedDict
from contextlib import asynccontextmanager

import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, Field

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from flux3 import Flux3  # noqa: E402

LORA_PATH = os.environ.get("LORA_PATH", os.path.join(ROOT, "output/mzgurdy_r32/mzgurdy_r32_000001250.safetensors"))
STATE = {}
LOCK = threading.Lock()


class GenerateRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=1000)
    seed: int = Field(0, ge=0, le=2**32 - 1)
    lora_scale: float = Field(1.0, ge=0.0, le=1.5)
    steps: int = Field(50, ge=1, le=100)
    width: int = Field(1024, ge=256, le=1536)
    height: int = Field(1024, ge=256, le=1536)


def encode(prompt):
    cache = STATE["cache"]
    if prompt in cache:
        cache.move_to_end(prompt)
        return cache[prompt]
    f, te = STATE["flux"], STATE["te"]
    with torch.no_grad():
        r = te(prompt=prompt, output=f.te_outputs, negative_prompt="")
    if not isinstance(r, dict):
        r = {f.te_outputs[0]: r}
    emb = {k: (v.to("cpu") if torch.is_tensor(v) else v) for k, v in r.items()}
    cache[prompt] = emb
    if len(cache) > 64:
        cache.popitem(last=False)
    return emb


@asynccontextmanager
async def lifespan(app):
    t = time.time()
    f = Flux3("base", fp8=True)
    te = f.te_block.init_pipeline(f.repo)
    te.load_components(dtype=torch.bfloat16)  # stays on the CPU
    f.load_denoiser()                          # FP8 transformer + VAE on the GPU
    f.set_lora(LORA_PATH, 1.0)
    STATE.update(flux=f, te=te, cache=OrderedDict(), load_s=round(time.time() - t, 1))
    yield
    STATE.clear()


app = FastAPI(title="FLUX 3 Image Klein + mzgurdy LoRA", lifespan=lifespan)


@app.get("/health")
def health():
    ok = "flux" in STATE
    return {"status": "ok" if ok else "loading", "model": "black-forest-labs/flux-3-image-klein-base",
            "lora": os.path.relpath(LORA_PATH, ROOT), "load_s": STATE.get("load_s"),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}


@app.post("/generate", responses={200: {"content": {"image/png": {}}}})
def generate(req: GenerateRequest):
    if "flux" not in STATE:
        raise HTTPException(503, "model is loading")
    w, h = req.width // 16 * 16, req.height // 16 * 16
    with LOCK:
        t = time.time()
        f = STATE["flux"]
        f.set_lora(LORA_PATH, req.lora_scale)
        img = f.generate(encode(req.prompt), req.seed, height=h, width=w, steps=req.steps)
        dt = round(time.time() - t, 1)
    buf = io.BytesIO()
    img.save(buf, format="PNG")  # PIL writes no EXIF here; settings go in the headers instead
    return Response(buf.getvalue(), media_type="image/png",
                    headers={"X-Seed": str(req.seed), "X-Lora-Scale": str(req.lora_scale),
                             "X-Steps": str(req.steps), "X-Size": f"{w}x{h}", "X-Gen-Seconds": str(dt)})
