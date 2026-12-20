# Evaluation protocol

This protocol uses a **fast track**. A full grid would be 25 prompts × 3 seeds × 4 strengths × 4 checkpoints. The fast track uses fewer images per cell, so the confidence intervals are wide.

## Model and sampling

- FLUX 3 Image Klein Base, `black-forest-labs/flux-3-image-klein-base` at commit `617a460237d5`.
- FP8 transformer (`variants/fp8r`).
- 1024×1024, 50 steps, CFG 3.5, `FlowMatchEulerDiscreteScheduler` (shift 6.93).
- Empty negative prompt, no prompt upsampler.
- Seed via `torch.Generator().manual_seed(seed)` on the CPU.
- Scripts: `scripts/flux3.py` and `scripts/eval_generate.py`.

LoRA:
- Run `mzgurdy_r32` (`configs/lora.yaml`), checkpoints at step 1250 and step 1500 (the last two).
- Loaded with diffusers `Flux3LoraLoaderMixin` onto the FP8 transformer.
- Strength 0 means no adapter is active.

Every image is logged in `experiments/generations.jsonl`. Each record has the prompt, seed, settings, model commit, LoRA file and strength, time and date.

## Prompt sets (`eval/prompts.yaml`)

| Set | Prompts | Trigger | Strengths | Seeds | Images per condition |
|---|---|---|---|---|---|
| studio | 3 (three-quarter, side, keybox close-up) | yes | 0, 0.8, 1.0 | 100, 101 | 6 |
| new scenes | 5 (street, tavern, stage, neon alley, oil painting) | yes | 0, 0.8, 1.0 | 100, 101 | 10 |
| other instruments | 2 (violin, accordion) | no | 0, 0.8, 1.0 | 100, 101 | 4 |
| plain word | 4 (the baseline gate prompts) | no | 0, 1.0 | 0, 1 | 8 |

- **Pairing.** Strength 0 is generated once and shared by both checkpoints, so every LoRA image has a no-LoRA partner with the same prompt and seed.
- **Plain word at strength 0.** These are the baseline gate images (`eval/baseline/gate/`), which have the same prompt, seed and settings.
- **Prompt text.** Trigger prompts contain "mzgurdy hurdy-gurdy", as the training captions do.

Totals:
- No-LoRA images: 20 (+ 8 reused).
- LoRA images: 2 checkpoints × (2 strengths × 20 + 1 strength × 8) = 96.

## Metrics

All yes/no judgements come from Qwen3-VL-4B-Instruct: the text encoder of the Base snapshot, bf16, greedy decoding (`scripts/score_mechanism.py`).
- Each question gets the image and the text below, plus " Answer with one word: yes or no."
- An answer that starts with "yes" counts as yes.
- The judge has not been validated yet (see Hand validation).

Mechanism checklist, 0 to 5, one point per yes:

| Item | Question, verbatim |
|---|---|
| crank | Look at this image. Is there a hurdy-gurdy hand crank: a bent metal rod with a handle, sticking out of the tail end (the wide end) of the instrument's body? |
| wheel | Look at this image. Is there a round wooden wheel set into the top of the instrument's body near its wide end, mostly hidden under a small arched cover, with the strings passing over it? |
| keybox | Look at this image. Is there a long narrow box running along the neck of the instrument, with a row of small wooden keys sticking out of its side? |
| strings | Look at this image. Are there strings stretched lengthwise along the top of the instrument's body? |
| body | Look at this image. Is the instrument's body shaped like a pear or a lute: rounded and deep at one end, narrowing towards the neck? |

Other yes/no judgements:

| Metric | Applied to | Question, verbatim |
|---|---|---|
| posture | prompts marked `posture: true` (street, stage, alley, plain musician) and the baseline musician prompt | Look at this image. Is a person playing the instrument by turning a crank at the instrument's end with one hand while pressing keys along the side of the neck with the other hand? |
| studio backdrop | new scenes | Look at this image. Is the object shown alone on a plain, empty studio backdrop, with no room, street, stage, furniture or other scenery around it? |

Derived metrics (`scripts/eval_metrics.py`):
- **core mechanism %**: share of trigger images with crank, wheel and keybox all yes.
- **studio-background rate**: share of new-scene images with a backdrop yes.
- **bleed**: share of other-instrument images with crank or keybox yes.
- **DINOv2 hold-out similarity**: `facebook/dinov2-base` (commit `f9e44c81`), CLS token, cosine. The reference is the held-out instrument, Met 1983.487.1: the mean over its 2 photos in `data/processed/holdout/`. Generated and reference images are converted to greyscale (3-channel) first, because both reference photos are black-and-white. Computed on the studio and new-scene images.
- **DINOv2 nearest training photo**: highest cosine to any of the 22 training photos, also greyscale. This is a memorisation signal, not a quality score.
- **CLIP score**: `openai/clip-vit-large-patch14` (commit `32bd6428`, https://huggingface.co/openai/clip-vit-large-patch14). Score = 100 × max(cos(image, text), 0), as in Hessel et al. 2021. The text is the prompt with "mzgurdy " removed, because CLIP has no meaning for the made-up word.

## Hand validation

I selected 20 images to score blind by hand with the same five items and the posture question: 10 without LoRA and 10 with LoRA, covering every prompt set, shuffled, with file names that hide the condition (`scripts/hand_check.py`). Reported: agreement per item (percent and Cohen's kappa) between my scores and the VLM. The form shows a labelled training photo and counts the wheel as present when its arched cover is visible, because the wheel itself sits inside the body. The VLM question asks for the wheel "mostly hidden under a small arched cover", so the two should agree on that reading.

Result (`tables/judge_validation.csv`, `scripts/hand_check.py compare`). I scored the 20 images once, quickly, for the overall impression rather than part by part; one rater, so these numbers are indicative. All 10 LoRA images in the sample come from step 1500 at strength 1.0, because the sample was drawn before the pick.

| Item | Agreement | Cohen's kappa | Yes, me | Yes, VLM |
|---|---|---|---|---|
| crank | 75 % | 0.00 | 5 | 0 |
| wheel | 60 % | -0.18 | 6 | 2 |
| keybox | 95 % | 0.90 | 8 | 9 |
| strings | 85 % | 0.63 | 16 | 13 |
| body | 65 % | 0.26 | 11 | 16 |
| posture (n = 4) | 25 % | 0.00 | 3 | 0 |

The VLM is usable for the keybox and roughly for strings. It is not usable for crank, wheel or posture: it said no to every crank and every playing posture I saw. I marked posture yes on one no-LoRA street image that has no crank, so my posture reading was looser than the question.

## Statistics

- Per condition (checkpoint × strength): mean, sd, n, and a 95 % bootstrap CI of the mean (10,000 resamples, seed 0).
- LoRA against no LoRA, paired on prompt × seed: Wilcoxon signed-rank, two-sided, zero differences dropped (`scipy.stats.wilcoxon`). Effect size is the matched-pairs rank-biserial correlation r.
- Pairs per test: 16 (checklist, DINOv2: studio + new scenes) and 20 (CLIP: all non-plain prompts).
- No correction for multiple comparisons. With n this small, p-values are indicative only.

Outputs: `tables/metrics.{csv,tex}`, `tables/paired_tests.{csv,tex}`, `tables/plain_word.csv`, `eval/results/metrics.json`.
