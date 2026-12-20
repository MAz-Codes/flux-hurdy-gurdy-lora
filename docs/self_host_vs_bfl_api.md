# Self-hosted LoRA or the BFL API

I read BFL's docs on 2026-12-20; sources are linked in each row. BFL's own notes say the LoRA endpoints are in public beta and that "pricing, parameters, and endpoint names may change before general availability".

**BFL's hosted Finetuning API no longer exists.** It was deprecated on 2025-10-31 with "no migration path available" ([release notes](https://docs.bfl.ai/release-notes.md)). It was replaced in April 2026 by "FLUX.2 LoRA Inference", a public beta where you train a LoRA yourself and upload the `.safetensors` file ([guide](https://docs.bfl.ai/flux_2/flux2_lora_inference.md)). That path serves FLUX.2 [klein] models only. FLUX 3 Image Klein is on the API, but without LoRA support. So the mzgurdy LoRA can only run self-hosted today.

| | This project: self-hosted | BFL API: FLUX.2 LoRA inference (beta) | BFL API: FLUX 3 Image Klein, no LoRA |
|---|---|---|---|
| Input | 22 photos, cleaned, captioned and trained by me | a LoRA you trained elsewhere (`.safetensors`), optional trigger phrase; BFL does not train | prompt only |
| Models | FLUX 3 Image Klein Base + LoRA | `flux-2-klein-4b`, `-9b`, `-9b-kv`, `-base-4b`, `-base-9b` (all `-finetuned`) | `/v1/flux-3-image-klein` (Distilled) ([docs](https://docs.bfl.ai/flux_3/flux3_image_klein.md)) |
| EU / GDPR | runs on my machine; no data leaves it | `api.eu.bfl.ai` is described as "GDPR compliant"; whether the LoRA endpoints run there is not stated ([integration guide](https://docs.bfl.ai/api_integration/integration_guidelines.md)) | same EU endpoint |
| Cost | hardware I own; energy about 245 W × 54 s = 3.7 Wh per 1024² image, about 0.15 kWh per training run (277 W peak × 26 min) | training: none (you train). Images: "billed at the same rate as their base endpoint", e.g. Klein 4B $0.014 for the first megapixel ([pricing](https://bfl.ai/pricing)) | $0.009 per 1K image, $0.008 at 768² ([pricing](https://bfl.ai/pricing)) |
| Data control | full: data, weights and outputs stay local | the LoRA is uploaded to BFL; retention of uploaded checkpoints is not stated. Outputs expire after 10 minutes. The privacy policy allows training on inputs and outputs unless you opt out ([privacy](https://bfl.ai/legal/privacy-policy)); enterprise contracts are excluded from that policy | as left, minus the LoRA |
| Time to first result | about 2 h of data work, 34 min of training, 54 s per image (this run) | your training time plus an upload; API latency not published | seconds; no training |
| Weights | mine, on disk | you keep your file; BFL keeps a copy for serving | n/a |

## When to pick which

- **Self-host** when the model must learn something new on FLUX 3 Image Klein, as here, or when data must not leave the building. It needs a GPU with 16 GB or more and someone who runs the pipeline.
- **BFL LoRA inference (beta)** when a FLUX.2 [klein] LoRA is good enough and you want hosted, billed-per-image serving without running GPUs. Training still happens on your side.
- **BFL API without a LoRA** when the base model already draws the subject. For the hurdy-gurdy it does not: crank, wheel and keybox appeared together in 0 of 32 baseline images (`eval/baseline/scores.csv`).

BFL's local training docs give numbers close to this run. Their FLUX 3 Image Klein LoRA recipe is rank 32, alpha 32, lr 1e-4, `timestep_type: shift`, 4000 steps, "about 4.5 hours" on one GPU ([docs](https://docs.bfl.ai/flux_3/flux3_image_klein.md)). I used the same rank, alpha, learning rate and timestep type with 1500 steps (fast track): 26 min on an RTX 5080.
