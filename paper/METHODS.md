# Methods

## Task and model

I tested whether a LoRA trained on a few museum photographs can teach FLUX 3 Image Klein Base an object it does not know. The hurdy-gurdy has a specific, checkable mechanism: a crank at the tail turns a wheel under an arched cover, and a keybox along the neck holds a row of keys. The base model was `black-forest-labs/flux-3-image-klein-base` at commit `617a460`, with the FP8 transformer variant (`variants/fp8r`) for inference.

## Baseline gate

Before collecting data I tested the base model on 4 prompts × 8 seeds (0 to 7) at 1024², 50 steps, CFG 3.5 and an empty negative prompt. A vision-language model judged each image on five yes/no items: crank, wheel, keybox, strings and body shape. Crank, wheel and keybox appeared together in 0 of 32 images (crank 1, wheel 5, keybox 9 of 32), and no musician image showed the playing posture (0 of 8). The gate required this failure before training could start.

## Data

All images came from the official open-access APIs of the Cleveland Museum of Art and The Metropolitan Museum of Art, and only from records the API marked CC0 or public domain. I found 32 photos of 7 instruments. I applied these rules in order (`scripts/preprocess_museum.py`, log in `data/processed/prep_log.csv`):
- I dropped photos with a short side below 1024 px (2).
- I cropped painted accession numbers where possible and dropped two photos where the number sat on the body.
- I held out every photo of one instrument, Met 1983.487.1 (2 photos), as a test reference.
- I capped each instrument at 8 photos, dropping 4 near-identical views by hand.
- I re-encoded from pixels to strip metadata and checked for near-duplicates by perceptual hash (none at Hamming distance 6 or less).
- I centre-cropped to the nearest aspect bucket.

22 training photos of 4 instruments remained, all French, from the 1700s to 1879.

## Captions

Qwen3-VL-4B-Instruct, the text encoder shipped with the model, answered three separate questions per photo: view, decoration and lighting, with greedy decoding. Each caption starts with the trigger "mzgurdy hurdy-gurdy" and ends with a backdrop phrase. A pixel rule on the image border chose that phrase from three options, so the backdrop is described as measured. Captions never name the mechanism. Answers with a mechanism word were retried once, then the phrase was removed. I set the view phrase by hand for four close-ups. The QA found 0 empty, duplicate or off-rule captions, with lengths of 25 to 33 words.

## Training

I trained with ostris/ai-toolkit (commit `e49a068`, `arch: flux3`) on one RTX 5080 (16 GB). Settings:
- LoRA rank 32, alpha 32, on the transformer's linear layers.
- AdamW 8-bit, learning rate 1e-4, batch size 1, 1500 steps.
- Flow-matching loss with `shift` timestep sampling, bf16, gradient checkpointing.
- Transformer and text encoder quantised to convrot8. Latents and text embeddings cached.
- Resolution 768 with aspect buckets, caption dropout 0.05, training seed 42.

Rank, alpha, learning rate and timestep type match BFL's published Klein recipe, with 1500 steps instead of 4000. I saved a checkpoint every 250 steps. A 100-step smoke run first checked memory: with `low_vram: true`, system RAM reached 23.8 GB and the out-of-memory daemon killed the job, so I trained with `low_vram: false`.

## Evaluation

I evaluated the last two checkpoints (1250 and 1500) at strengths 0.8 and 1.0 against no LoRA, with the same sampler settings as the baseline and seeds 100 and 101. The prompt sets were 3 studio views and 5 new scenes (street, tavern, stage, neon alley, oil painting), all with the trigger. Violin and accordion prompts without the trigger tested bleed, and the four gate prompts tested the plain word "hurdy-gurdy" at seeds 0 and 1. Strength 0 was generated once, so every LoRA image had a partner with the same prompt and seed. In total there were 116 images.

Metrics (`eval/PROTOCOL.md` has the verbatim questions):
- The five-item checklist and a playing-posture question, judged by the same VLM.
- Studio-backdrop rate in new scenes, and bleed (crank or keybox in violin and accordion images).
- DINOv2-base cosine similarity to the held-out instrument, in greyscale because both reference photos are black and white, and to the nearest training photo as a copying signal.
- CLIPScore (ViT-L/14) against the prompt with the trigger word removed.

For each condition I report mean, sd, n and a 95 % bootstrap CI (10,000 resamples). LoRA and no-LoRA images were compared with the two-sided Wilcoxon signed-rank test on prompt-seed pairs, with the matched-pairs rank-biserial correlation as effect size and no multiple-comparison correction. I scored 20 blinded images by hand, once and for the overall impression, to measure agreement with the VLM judge.

## Reproducibility

Every image is logged with prompt, seed, settings, model commit, LoRA file and strength (`experiments/generations.jsonl`); versions are pinned in `requirements*.txt` and `experiments/ENV.md`.
