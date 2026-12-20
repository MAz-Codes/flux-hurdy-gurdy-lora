# Figure captions

Every panel: FLUX 3 Image Klein Base, FP8, 1024², 50 steps, CFG 3.5, empty negative prompt. Prompt, seed and settings for every image are in `experiments/generations.jsonl`.

- `fig01_pipeline`: Pipeline: baseline, CC0 museum sources, cleaning, balancing and hold-out, captions, training, evaluation.
- `fig02_baseline` (README: `assets/baseline.jpg`): Base model, strength 0, the baseline gate prompts verbatim. Across all 32 gate images the VLM found crank, wheel and keybox together in 0 and the correct playing posture in 0 of 8.
- `fig03_sources` (README: `assets/sources.jpg`): One photo per instrument with museum and accession number. Met 1983.487.1 is the held-out test instrument; two Met photos were too small.
- `fig04_dataset` (README: `assets/dataset.jpg`): 8 of the 22 training images with their captions (prefix omitted).
- `fig05_before_after` (README: `assets/before_after.jpg`): Paired images, checkpoint 1250, strength 0 vs 1.0. Prompts in eval/prompts.yaml (studio_threequarter, scene_tavern, scene_stage).
- `fig06_strength` (README: `assets/strength.jpg`): LoRA strength 0 / 0.8 / 1.0, checkpoint 1250, seed 101. The fast track has no 0.6 (eval/PROTOCOL.md).
- `fig07_hero` (README: `assets/hero.jpg`): New scenes, none in the training data. Checkpoint 1250, strength 1.0, prompts in eval/prompts.yaml.
- `fig08_failures` (README: `assets/failures.jpg`): Failure cases: in the neon alley at step 1500 the instrument is held upright like a lute and the keybox is only partly drawn; at step 1250 the street player holds it on the lap and only presses the keys (other players do turn the crank, eval/report.md); a coiled cord copied from training instrument CMA 2020.422 appears in 4 of 6 studio images at step 1250, strength 1.0, and at step 1500.
- `fig09_metrics` (README: `assets/metrics.png`): Metric means against training step, n = 16 trigger images per point (CLIP: 20). Step 0 is the shared no-LoRA baseline. Only the last two checkpoints were evaluated (fast track).
- `train_loss_mzgurdy_r32`: training loss per step and its EMA (span 50), `output/mzgurdy_r32/loss.csv`.
