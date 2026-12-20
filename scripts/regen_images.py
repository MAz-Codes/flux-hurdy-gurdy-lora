"""Regenerate logged images that are not on disk (they are gitignored), from their records in
experiments/generations.jsonl: same prompt, seed, steps, size, LoRA file and strength.

Usage: python scripts/regen_images.py <relative/path.png> [...]
       python scripts/regen_images.py --figures   # every figure input that make_figures.py reports missing
Needs the Base model snapshot (scripts/download_models.py base) and the LoRA checkpoints the records name.
Does not append to the log. Optional --compare-to <dir>: for each image, the largest pixel difference
against a file with the same relative path under <dir> (a determinism check).
"""
import json, os, subprocess, sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from explog import ROOT  # noqa: E402

LOG = os.path.join(ROOT, "experiments/generations.jsonl")


def records(paths):
    want, found = set(paths), {}
    for line in open(LOG):
        r = json.loads(line)
        if r["file"] in want:
            found[r["file"]] = r  # last record wins, as in eval_metrics.py
    lost = want - set(found)
    if lost:
        sys.exit("no log record for: " + ", ".join(sorted(lost)))
    return [found[p] for p in paths]


def main(argv):
    compare = None
    if "--compare-to" in argv:
        i = argv.index("--compare-to"); compare = argv[i + 1]; argv = argv[:i] + argv[i + 2:]
    if argv == ["--figures"]:
        out = subprocess.run([sys.executable, os.path.join(ROOT, "scripts/make_figures.py"), "--list-missing"],
                             capture_output=True, text=True, check=True, cwd=ROOT).stdout.split()
        argv = [p for p in out if p.endswith(".png")]
        raw = [p for p in out if not p.endswith(".png")]
        if raw:
            print("not generated images, fetch with scripts/fetch_museum.py:", *raw)
    todo = [r for r in records(argv) if not os.path.exists(os.path.join(ROOT, r["file"]))]
    print(f"{len(todo)} images to regenerate", flush=True)
    if todo:
        from flux3 import Flux3
        f = Flux3("base", fp8=True)
        prompts = sorted({r["prompt"] for r in todo})
        emb = dict(zip(prompts, f.encode(prompts)))
        f.load_denoiser()
        for r in sorted(todo, key=lambda r: (r["lora_checkpoint"] or "", r["lora_strength"])):
            assert r["transformer_weights"] == "fp8r" and r["model_commit"].startswith("617a4602"), r["file"]
            ck = r["lora_checkpoint"] and os.path.join(ROOT, r["lora_checkpoint"])
            f.set_lora(ck, r["lora_strength"])
            w, h = map(int, r["resolution"].split("x"))
            img = f.generate(emb[r["prompt"]], r["seed"], height=h, width=w, steps=r["steps"])
            path = os.path.join(ROOT, r["file"])
            os.makedirs(os.path.dirname(path), exist_ok=True)
            img.save(path)
            print(r["file"], flush=True)
    if compare:
        for p in argv:
            a = np.asarray(Image.open(os.path.join(ROOT, p)).convert("RGB"), dtype=np.int16)
            b = np.asarray(Image.open(os.path.join(compare, p)).convert("RGB"), dtype=np.int16)
            d = np.abs(a - b)
            print(f"{p}: max diff {d.max()}, mean diff {d.mean():.3f}")


if __name__ == "__main__":
    main(sys.argv[1:])
