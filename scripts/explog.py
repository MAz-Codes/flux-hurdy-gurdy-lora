"""Research record helpers: every generated image is logged with its settings.

log_generation() appends one JSON line per generated image to experiments/generations.jsonl with file, prompt,
seed, steps, guidance, resolution, sampler/scheduler, model repo + Hugging Face commit, LoRA checkpoint + strength,
reference images, GPU, time taken and date.
"""
import datetime as _dt
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GEN_LOG = ROOT / "experiments" / "generations.jsonl"


def hf_commit(repo: str) -> str | None:
    """Commit hash of the locally cached snapshot (refs/main in the project HF cache)."""
    cache = Path(os.environ.get("HF_HUB_CACHE", ROOT / ".hf-cache"))
    base = cache / f"models--{repo.replace('/', '--')}"
    ref = base / "refs" / "main"
    if ref.exists():
        return ref.read_text().strip()
    snaps = sorted(p.name for p in (base / "snapshots").glob("*")) if (base / "snapshots").exists() else []
    return snaps[0] if len(snaps) == 1 else None  # loaded by pinned revision: no refs/main, one snapshot


def gpu_name() -> str:
    try:
        import torch
        return torch.cuda.get_device_name(0)
    except Exception:
        return "unknown"


def rel(p) -> str:
    """Project-relative path (no absolute paths or usernames in public logs)."""
    try:
        return str(Path(p).resolve().relative_to(ROOT))
    except ValueError:
        return str(p)


def log_generation(*, file, prompt, seed, steps, guidance, width, height, scheduler, model_repo,
                   lora=None, lora_strength=0.0, references=None, gen_s=None, transformer="fp8r",
                   experiment=None, extra=None):
    rec = dict(
        file=rel(file), experiment=experiment, prompt=prompt, seed=seed, steps=steps, guidance=guidance,
        resolution=f"{width}x{height}", scheduler=scheduler, model_repo=model_repo,
        model_commit=hf_commit(model_repo), transformer_weights=transformer,
        lora_checkpoint=rel(lora) if lora else None, lora_strength=lora_strength,
        references=[rel(r) for r in (references or [])], gpu=gpu_name(), gen_s=gen_s,
        date=_dt.datetime.now().astimezone().isoformat(timespec="seconds"),
    )
    if extra:
        rec.update(extra)
    GEN_LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(GEN_LOG, "a") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return rec
