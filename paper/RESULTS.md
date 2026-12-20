# Results

Source tables: `tables/metrics.csv`, `tables/paired_tests.csv`, `tables/plain_word.csv` (LaTeX versions next to them). Figures: `figures/` with captions in `figures/CAPTIONS.md`.

## Training

1500 steps took 26 min 14 s (1.05 s/step), 34 min wall-clock including model load, caching and samples. Peak GPU memory was 10.8 GiB, peak system RAM 12.5 GB, GPU maximum 67 °C. The loss is noisy, as flow-matching losses with random timesteps are; its EMA (span 50) ended at 0.600 (`figures/train_loss_mzgurdy_r32.pdf`). In the training samples a deep bowl body with a box along the neck appeared from step 250. A coiled cord copied from one training instrument appeared from step 750.

## Main result

Studio and new-scene prompts with the trigger, seeds 100 and 101. Mean ± sd. n is 16 except posture (6), studio background (10), bleed (4) and CLIP (20).

| Step | Strength | Checklist 0-5 | Core mechanism | Posture | DINOv2 hold-out | Nearest training photo | Studio background | Bleed | CLIP |
|---|---|---|---|---|---|---|---|---|---|
| none | 0 | 2.06 ± 0.57 | 0 % | 0 % | 0.26 ± 0.08 | 0.44 ± 0.08 | 0 % | 0 % | 27.5 ± 2.4 |
| 1250 | 0.8 | 2.75 ± 0.58 | 0 % | 0 % | 0.48 ± 0.15 | 0.64 ± 0.11 | 0 % | 0 % | 29.6 ± 2.3 |
| 1250 | 1.0 | 2.81 ± 0.54 | 0 % | 0 % | 0.49 ± 0.16 | 0.61 ± 0.14 | 0 % | 0 % | 30.4 ± 2.6 |
| 1500 | 0.8 | 3.25 ± 1.00 | 12 % | 0 % | 0.45 ± 0.17 | 0.64 ± 0.12 | 0 % | 0 % | 28.9 ± 2.3 |
| 1500 | 1.0 | 2.88 ± 0.62 | 0 % | 0 % | 0.50 ± 0.13 | 0.64 ± 0.11 | 0 % | 0 % | 29.6 ± 2.8 |

Paired against no LoRA (Wilcoxon signed-rank, two-sided; r is the matched-pairs rank-biserial correlation):

| Step | Strength | Checklist diff, p, r | DINOv2 diff, p, r | CLIP diff, p, r |
|---|---|---|---|---|
| 1250 | 0.8 | +0.69, 0.016, 0.85 | +0.22, 3e-5, 1.00 | +2.1, 7e-4, 0.81 |
| 1250 | 1.0 | +0.75, 0.009, 0.86 | +0.23, 6e-5, 0.99 | +2.9, 3e-4, 0.86 |
| 1500 | 0.8 | +1.19, 0.002, 1.00 | +0.19, 3e-5, 1.00 | +1.4, 0.017, 0.60 |
| 1500 | 1.0 | +0.81, 0.001, 1.00 | +0.24, 3e-5, 1.00 | +2.1, 0.007, 0.67 |

DINOv2 similarity to an instrument the LoRA never saw rose from 0.26 to between 0.45 and 0.50, and it rose in every one of the 16 pairs at three of the four conditions (15 of 16 at step 1250, strength 1.0). The checklist rose by 0.7 to 1.2 points, mostly from the keybox. CLIP agreement with the prompt rose too, so the scenes were kept, not replaced by the studio look of the training photos.

## Per item

VLM yes counts out of 16 (crank, wheel and body rows are unreliable, see Judge validation):

| Item | No LoRA | 1250 x0.8 | 1250 x1.0 | 1500 x0.8 | 1500 x1.0 |
|---|---|---|---|---|---|
| crank | 0 | 0 | 1 | 2 | 2 |
| wheel | 1 | 1 | 1 | 6 | 0 |
| keybox | 4 | 14 | 15 | 13 | 15 |
| strings | 12 | 14 | 14 | 15 | 14 |
| body | 16 | 15 | 14 | 16 | 15 |

## Plain word

Without the trigger ("a photo of a hurdy-gurdy" and the other gate prompts, n = 8), the checklist went from 2.38 to 2.63 (step 1250, p 0.75) and 2.88 (step 1500, p 0.22). The LoRA did not reliably change the plain word, which is expected: the captions tied the mechanism to "mzgurdy hurdy-gurdy".

## Failures

- Playing posture was weak. The VLM found it in 0 of 24 LoRA posture images, but the blind hand check found it in 2 of 3 step-1500 images with a player. Many players held the instrument on the lap and only pressed the keys. No training photo shows a player.
- At step 1500, 3 of 4 neon-alley images showed a lute-like instrument held upright. Step 1250 had no such case.
- At step 1250, strength 1.0, 4 of 6 studio images showed a coiled cord copied from CMA 2020.422 (8 of 22 training images).
- The VLM judge under-counted crank and wheel (next section). It also said yes to a wheel in one base image that has none.

## Pick

Step 1250 at strength 1.0, for having no visual failures, the highest CLIP and the lowest nearest-training-photo similarity of the LoRA conditions (`eval/report.md`). The checklist CIs of all four LoRA conditions overlap.

## Judge validation

I scored 20 blind images (10 no LoRA, 10 at step 1500, strength 1.0) once, for the overall impression; one rater, so the numbers are indicative (`tables/judge_validation.csv`).

| Item | Agreement | Cohen's kappa | Yes, hand | Yes, VLM |
|---|---|---|---|---|
| crank | 75 % | 0.00 | 5 | 0 |
| wheel | 60 % | -0.18 | 6 | 2 |
| keybox | 95 % | 0.90 | 8 | 9 |
| strings | 85 % | 0.63 | 16 | 13 |
| body | 65 % | 0.26 | 11 | 16 |
| posture (n = 4) | 25 % | 0.00 | 3 | 0 |

The VLM is usable for the keybox, roughly for strings, and not for crank, wheel, body or posture. By hand, crank, wheel cover and keybox appeared together in 5 of 8 LoRA images and 0 of 8 no-LoRA images on the hurdy-gurdy prompts (Fisher exact, two-sided p = 0.026). The VLM checklist therefore understates the effect; the keybox and DINOv2 results do not depend on the weak items.

## Deployment checks

- API (`api/app.py`, FastAPI): 54 s per 1024² image with a cached prompt, 61 s with a new prompt (CPU text encoding), peak RAM 9.9 GB, peak GPU memory 12 GiB. Pixel correlation with the evaluation image for the same prompt and seed: 0.966.
- ComfyUI 0.49.3 with BFL's workflow plus a LoRA node: 44 s per image. Pixel correlation with the diffusers image: 0.909 with the LoRA, 0.536 without.

## Not done

Fast track: checkpoints 250 to 1000, strength 0.6, a third seed and a rank ablation (16, 64) were not run.
