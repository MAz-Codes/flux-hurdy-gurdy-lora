# Evaluation report

Protocol: `eval/PROTOCOL.md` (fast track). Numbers: `tables/metrics.csv`, `tables/paired_tests.csv`, `tables/plain_word.csv`. All 116 images: `eval/results/images/`, logged in `experiments/generations.jsonl`.

## Pick

**I picked checkpoint 1250 at strength 1.0.**
- In my visual read, all 16 trigger images (studio and new scenes) show a recognisable hurdy-gurdy: bowl body, keybox with keys, arched wheel cover, peg head.
- At step 1500, 3 of 4 neon-alley images (strength 0.8 at both seeds, strength 1.0 at seed 101) show an instrument held upright like a lute, with the keybox only partly drawn.
- Of the four LoRA conditions, 1250 at 1.0 had the highest CLIP score (30.4) and the lowest similarity to the nearest training photo (0.607). The lower that similarity, the less the image copies one photo.
- The checklist means of all four LoRA conditions overlap within their 95 % CIs, so the checklist did not decide the pick.

My blind hand check (below) covered step 1500 images only, so it does not change the pick.

## Numbers

Studio and new-scene prompts, trigger "mzgurdy hurdy-gurdy", seeds 100 and 101, n = 16 per row (CLIP: n = 20, including the violin and accordion prompts).

| Step | Strength | Checklist (0-5) | Core mechanism | DINOv2 hold-out | Nearest training photo | CLIP |
|---|---|---|---|---|---|---|
| none | 0 | 2.06 ± 0.57 | 0 % | 0.259 ± 0.078 | 0.440 | 27.5 |
| 1250 | 0.8 | 2.75 ± 0.58 | 0 % | 0.482 ± 0.151 | 0.641 | 29.6 |
| 1250 | 1.0 | 2.81 ± 0.54 | 0 % | 0.486 ± 0.164 | 0.607 | 30.4 |
| 1500 | 0.8 | 3.25 ± 1.00 | 12 % | 0.452 ± 0.167 | 0.635 | 28.9 |
| 1500 | 1.0 | 2.88 ± 0.62 | 0 % | 0.495 ± 0.131 | 0.644 | 29.6 |

Paired against no LoRA (same prompt and seed, Wilcoxon signed-rank):
- Checklist: +0.69 to +1.19 points, p 0.001 to 0.016, r 0.85 to 1.0.
- DINOv2 hold-out: +0.19 to +0.24, p < 0.0001, r 0.99 to 1.0. The held-out instrument, Met 1983.487.1, was never seen in training, so this gain is not memorisation of one photo.
- CLIP: +1.4 to +2.9, p 0.0003 to 0.017.

Every row: posture 0 of 6, studio backdrop in new scenes 0 of 10, bleed into violin and accordion 0 of 4.

Plain word (prompt says "hurdy-gurdy", no trigger, n = 8): no LoRA 2.38, step 1250 2.63 (p 0.75), step 1500 2.88 (p 0.22). The LoRA did not reliably change the plain word.

## Per item

Yes counts out of 16, from the VLM judge. The hand check showed the crank, wheel and posture rows are unreliable (see The judge):

| Item | No LoRA | 1250 x0.8 | 1250 x1.0 | 1500 x0.8 | 1500 x1.0 |
|---|---|---|---|---|---|
| crank | 0 | 0 | 1 | 2 | 2 |
| wheel | 1 | 1 | 1 | 6 | 0 |
| keybox | 4 | 14 | 15 | 13 | 15 |
| strings | 12 | 14 | 14 | 15 | 14 |
| body | 16 | 15 | 14 | 16 | 15 |

The keybox drove most of the checklist gain. The base model already drew a lute-shaped body with strings, so those two items had little room to rise.

## Failures

`assets/failures.jpg` shows one of each.
- **Crank and playing posture are unreliable.** The VLM found the playing posture in 0 of 24 LoRA posture images and a crank in 1 to 2 of 16 per condition. My first visual read agreed, but the blind hand check found a crank in 5 of 8 step-1500 images and the playing posture in 2 of 3. Many players still hold the instrument across the lap and only press the keys, as in the street image at step 1250, seed 101.
- Lute posture in the neon alley at step 1500, as described above.
- Copied cord. A coiled cord from the 2020.422 photos appears in 4 of the 6 studio images at step 1250, strength 1.0, and at step 1500. It first showed up in the training samples at step 750. 8 of the 22 training images show this one instrument.
- In the street prompt at step 1250, seed 100, the man holds a hand to his mouth and is not playing.

## The judge

I scored 20 blind images once, for the overall impression (`eval/PROTOCOL.md`, `tables/judge_validation.csv`). One rater, so the numbers are indicative.
- The VLM agreed with me on the keybox (95 %, kappa 0.90) and roughly on strings (85 %, kappa 0.63).
- It did not agree on crank (kappa 0.00), wheel (-0.18), body (0.26) or posture (0.00). It said no to all 5 cranks and all 3 playing postures I marked.
- In my scores, crank, wheel cover and keybox appeared together in 5 of 8 LoRA images (step 1500, strength 1.0) and 0 of 8 no-LoRA images, on the same hurdy-gurdy prompts (Fisher exact, two-sided p = 0.026). The keybox: 8 of 8 against 0 of 8.
- So the VLM checklist understates the LoRA's effect. The keybox and DINOv2 results stand on their own; the crank, wheel, core-mechanism and posture numbers from the VLM do not.

## Not done (fast track)

- Checkpoints 250 to 1000 and strength 0.6 were not evaluated.
- No rank ablation. Next step: rank 16 and 64 at the same steps.
- Seeds 100 and 101 only, so the CIs are wide.
- More crank and playing-posture images in the training data would be the first fix. None of the CC0 museum photos shows a person playing.
