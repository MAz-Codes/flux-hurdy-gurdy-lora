"""Baseline gate: 4 prompts x 8 seeds, FLUX 3 Image Klein Base, no LoRA (strength 0).

Prompts are passed verbatim (no prompt upsampler). Every image goes to eval/baseline/gate/ and
one line per image to experiments/generations.jsonl (experiment="baseline_gate").
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from flux3 import Flux3

PROMPTS = {
    "photo": "a photo of a hurdy-gurdy",
    "musician": "a musician playing a hurdy-gurdy",
    "table": "a hurdy-gurdy on a wooden table",
    "keybox": "close-up of a hurdy-gurdy keybox",
}
SEEDS = [int(s) for s in next(l for l in open("eval/seeds.txt") if l.startswith("baseline:")).split(":")[1].split()]

f = Flux3("base", fp8=True)
embs = dict(zip(PROMPTS, f.encode(list(PROMPTS.values()))))
f.load_denoiser()
for k, p in PROMPTS.items():
    for s in SEEDS:
        fn = f"eval/baseline/gate/{k}_s{s}.png"
        if Path(fn).exists():
            continue
        f.generate_logged(embs[k], s, fn, p, experiment="baseline_gate", extra={"prompt_id": k})
        print(fn, flush=True)
