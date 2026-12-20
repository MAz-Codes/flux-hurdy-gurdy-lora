"""Download the FLUX 3 Image Klein packages used by this project (diffusers layout + reference/ai-toolkit root files)."""
import sys
from huggingface_hub import snapshot_download

COMMON = ["modular_model_index.json", "README.md", "LICENSE.md", "NOTICE.md", "variants/fp8r/*",
          "text_encoder/*", "transformer/*", "vae/*"]
# root single-file package (ai-toolkit / reference code / ComfyUI): model.safetensors, ae.safetensors, config, manifest
ROOT = ["model.safetensors", "config.json", "manifest.json", "ae.safetensors"]

# Commits this project used (experiments/ENV.md). configs/lora.yaml points at the Base snapshot folder.
REVISION = {"distilled": "3b767ff9b5261d71645e2ec49d87d298d955238d",
            "base": "617a460237d514f6affc64684ca4e7fb2edecd5c"}

which = sys.argv[1:] or ["distilled", "base"]
for w in which:
    repo = {"distilled": "black-forest-labs/flux-3-image-klein",
            "base": "black-forest-labs/flux-3-image-klein-base"}[w]
    pats = COMMON + (ROOT if w == "base" else [])
    p = snapshot_download(repo, revision=REVISION[w], allow_patterns=pats)
    print(w, "->", p, flush=True)
