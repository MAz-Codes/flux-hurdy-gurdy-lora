# FLUX 3 Image Klein 'hurdy-gurdy' LoRA

FLUX 3 Image Klein could not draw a niche instrument, the hurdy-gurdy. I trained a LoRA on 22 public-domain museum photos to teach it the instrument, then measured whether it worked.

![Six new scenes with a hurdy-gurdy, made with the LoRA](assets/hero.jpg)
*Made with the LoRA (checkpoint 1250, strength 1.0). Everything except the museum photos is AI-generated.*

## What this shows

- Without the LoRA, the model drew the instrument's keybox in 4 of 16 test images. With it, in 15 of 16, and the street, stage and tavern scenes stayed as prompted.
- Training took 26 minutes on a single 16 GB consumer GPU.
- I checked the results three ways: an automatic judge, my own blind scoring, and image similarity to an instrument the model never saw during training.

## Results

![Same prompt and seed without and with the LoRA](assets/before_after.jpg)

Fast-track evaluation: 2 seeds, n = 16 per cell (CLIP: 20).

| Checkpoint | Strength | Checklist, 0 to 5 (n 16) | Similarity to held-out instrument (n 16) | CLIP score (n 20) |
|---|---|---|---|---|
| no LoRA | 0 | 2.06 ± 0.57 | 0.26 ± 0.08 | 27.5 ± 2.4 |
| 1250 | 0.8 | 2.75 ± 0.58 | 0.48 ± 0.15 | 29.6 ± 2.3 |
| 1250, chosen | 1.0 | 2.81 ± 0.54 | 0.49 ± 0.16 | 30.4 ± 2.6 |
| 1500 | 0.8 | 3.25 ± 1.00 | 0.45 ± 0.17 | 28.9 ± 2.3 |
| 1500 | 1.0 | 2.88 ± 0.62 | 0.50 ± 0.13 | 29.6 ± 2.8 |

The checklist comes from a vision-language model answering five yes/no questions about the instrument's parts (mean ± sd). Similarity to the held-out instrument (DINOv2) roughly doubled, from 0.26 to 0.49 (p < 0.001). The automatic judge turned out to miss cranks: when I scored a small sample blind (8 images per side), crank, wheel cover and keybox appeared together in 5 of 8 LoRA images and in none of the 8 without it. No studio background leaked into the new scenes, and violin and accordion prompts came out unchanged.

I chose 1250 at 1.0 over 1500 at 0.8, despite its lower checklist mean, because that gap is within noise (sd 1.00, overlapping 95 % intervals), 1250 at 1.0 scores higher on similarity and CLIP, and at step 1500 three of four neon-alley images turned the instrument into an upright lute.

| GPU | Steps | Time | Peak VRAM | s/step | Rank | lr | Resolution |
|---|---|---|---|---|---|---|---|
| RTX 5080 16 GB | 1500 | 26 min | 10.8 GiB | 1.05 | 32 | 1e-4 | 768 |

![LoRA strength 0, 0.8 and 1.0](assets/strength.jpg)

## How it works

1. First I checked that the base model really fails: across 32 images it never drew the crank, wheel and keybox together.

   ![Base model failures](assets/baseline.jpg)

2. The photos come from the open-access APIs of the Cleveland Museum of Art and The Met: 32 CC0 photos of 7 instruments. I kept one instrument (Met 1983.487.1) out of training to test against.

   ![One photo per instrument](assets/sources.jpg)

3. I dropped 2 low-resolution photos (the only photos of 2 instruments), 2 with accession numbers painted on the instrument and 4 near-duplicates, which left 22 training photos plus the 2 held-out ones ([data card](data/DATASET.md)).
4. Each caption starts with the trigger "mzgurdy hurdy-gurdy" and describes the view, decoration, lighting and background, but never the mechanism, so the trigger has to carry it.

   ![Training images with captions](assets/dataset.jpg)

5. I trained with [ai-toolkit](https://github.com/ostris/ai-toolkit) ([config](configs/lora.yaml)):

   | Setting | Value |
   |---|---|
   | LoRA rank, alpha | 32, 32 |
   | Optimiser, learning rate | AdamW 8-bit, 1e-4 |
   | Steps, batch size | 1500, 1 |
   | Timestep sampling | flow matching, `shift` |
   | Quantisation | convrot8 (transformer and text encoder) |
   | Caption dropout, seed | 0.05, 42 |

6. For the evaluation I generated 116 images, each LoRA image paired with a no-LoRA image from the same prompt and seed ([protocol](eval/PROTOCOL.md), [report](eval/report.md)).

How this compares with BFL's hosted API (LoRA support, cost, data control): [docs/self_host_vs_bfl_api.md](docs/self_host_vs_bfl_api.md).

## Run it yourself

Linux, a 16 GB NVIDIA GPU, 32 GB RAM, Python 3.11 and [uv](https://docs.astral.sh/uv/). The base model is gated: accept its [licence](https://huggingface.co/black-forest-labs/flux-3-image-klein-base) on Hugging Face and run `hf auth login` first.

```bash
uv venv .venv-train -p 3.11 && uv pip install -p .venv-train --index-strategy unsafe-best-match -r requirements.txt
uv venv .venv-aitk -p 3.11 && uv pip install -p .venv-aitk --index-strategy unsafe-best-match -r requirements-train.txt
git clone https://github.com/ostris/ai-toolkit third_party/ai-toolkit && git -C third_party/ai-toolkit checkout e49a068
```

```bash
source scripts/env.sh && python scripts/download_models.py base                       # model weights
FLUX_VENV=.venv-aitk bash -c 'source scripts/env.sh && python scripts/train.py configs/lora.yaml'  # training
python scripts/eval_generate.py output/mzgurdy_r32/mzgurdy_r32_000001250.safetensors   # evaluation images
uvicorn api.app:app --host 127.0.0.1 --port 8000                                       # API
```

```bash
curl -X POST http://127.0.0.1:8000/generate -H 'Content-Type: application/json' \
  -d '{"prompt": "a street musician playing a mzgurdy hurdy-gurdy in a busy city square, daylight", "seed": 100}' \
  -o hurdy_gurdy.png
```

The API returns a 1024² PNG in about 54 s. A ComfyUI workflow is in [comfy/](comfy/README.md).

## Limitations

- 7 instruments found: 4 in training and 1 held out (Met 1983.487.1), all French, from the 1700s to 1879; 2 dropped because their only photos were too small.
- Studio photos only, and none shows a player: in new scenes, players often only press the keys.
- Fast-track evaluation: 2 checkpoints, 2 seeds, n = 16 per cell, and a blind hand check of 8 images per side.

## Reproducibility

[reproduce.sh](reproduce.sh) rebuilds every table and figure from the logged runs (bit-identical on a clean clone); the write-up is in [paper/](paper/).

## Licence and data

- Photos: CC0, [Cleveland Museum of Art](https://openaccess-api.clevelandart.org/) and [The Metropolitan Museum of Art](https://metmuseum.github.io/) open-access APIs. Thanks to both museums.
- Model: FLUX 3 Image Klein Base, [FLUX Kommunity License](https://huggingface.co/black-forest-labs/flux-3-image-klein-base/blob/main/LICENSE.md) (non-commercial); the LoRA is a derivative under it. The weights are not included in this repo. Not affiliated with Black Forest Labs.
- Code: MIT ([LICENSE](LICENSE)).

## Author

Misagh Azimi · [misaghazimi.com](https://misaghazimi.com) · [GitHub](https://github.com/MAz-Codes) · [LinkedIn](https://www.linkedin.com/in/misagh-azimi)
