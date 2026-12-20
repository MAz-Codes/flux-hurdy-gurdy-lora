# ComfyUI workflow: FLUX 3 Image Klein Base + mzgurdy LoRA

`flux_klein_hurdy_gurdy.json` is in ComfyUI **API format** (load it with Workflow → Open, or POST it to `/prompt`). It follows BFL's own base text-to-image workflow (`workflows/flux3_klein_base_int8_t2i.json` in `black-forest-labs/flux-3-image-klein-comfy`, commit `09192d1`) with two changes. First, a `LoraLoaderModelOnly` node sits between `UNETLoader` and `ModelSamplingFlux`. Second, there is no prompt upsampler, matching how the evaluation images were made.

Files under `ComfyUI/models/`:

| Folder | File | Source |
|---|---|---|
| `diffusion_models/` | `flux3-image-klein-base-bf16.safetensors` | `black-forest-labs/flux-3-image-klein-comfy` |
| `text_encoders/` | `qwen3vl_4b_int8_convrot.safetensors` | same repo |
| `vae/` | `flux2-vae.safetensors` | same repo |
| `loras/` | `mzgurdy_hurdy_gurdy_r32.safetensors` | this project: a renamed copy of the step-1250 checkpoint (`output/mzgurdy_r32/mzgurdy_r32_000001250.safetensors`) |

Settings: 1024×1024, 50 steps, CFG 3.5, euler / simple, shift log(6.93) = 1.93586 (the model's reference shift), empty negative prompt, seed 100, LoRA strength 1.0.

Status: **tested** on 2026-12-20, ComfyUI 0.49.3 (desktop install, port 8188), RTX 5080, through the API with `scripts/comfy_test.py`. One 1024² image with 50 steps took 44 s, including model load. GPU memory in use peaked at 14.6 GiB (ComfyUI's own memory management).

LoRA check, prompt "a street musician playing a mzgurdy hurdy-gurdy in a busy city square, daylight", seed 100 (`test/comfy_vs_diffusers.jpg`):

| | pixel correlation with the diffusers image | mean abs. difference |
|---|---|---|
| ComfyUI, LoRA 1.0 vs diffusers, LoRA 1.0 (step 1500) | 0.909 | 13.8 / 255 |
| ComfyUI, LoRA 0 vs diffusers, no LoRA | 0.536 | 42.4 / 255 |
| ComfyUI, LoRA 1.0 vs diffusers, LoRA 1.0 (step 1250, file `mzgurdy_hurdy_gurdy_r32.safetensors`) | 0.926 | 12.0 / 255 |

With the LoRA, both stacks draw the same composition and the same instrument. The LoRA loads in ComfyUI without key conversion. The remaining difference comes from different weights (bf16 transformer and int8 text encoder in ComfyUI, against an FP8 transformer and a bf16 text encoder in diffusers) and from different attention kernels.

To run it again (ComfyUI running on port 8188):

```sh
curl -s -X POST http://127.0.0.1:8188/prompt -H 'Content-Type: application/json' \
  -d "{\"prompt\": $(cat comfy/flux_klein_hurdy_gurdy.json)}"
```
