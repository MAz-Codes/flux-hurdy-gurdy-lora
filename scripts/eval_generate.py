"""Evaluation images (fast track), paired across strengths and checkpoints.

Usage: python scripts/eval_generate.py <lora.safetensors> [<lora.safetensors> ...]
Base model FP8, 1024x1024, 50 steps, CFG 3.5 (same as the baseline). Prompts from
eval/prompts.yaml, seeds from eval/seeds.txt. Every image is logged to
experiments/generations.jsonl (experiment "eval_fast"). Existing files are skipped, so the run
can resume. Plain-word prompts at strength 0 are not regenerated: they are the baseline gate
images with the same prompt and seed (eval/baseline/gate/).
"""
import os, re, sys
import yaml
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from explog import ROOT
from flux3 import Flux3

OUT = os.path.join(ROOT, "eval/results/images")
EXP = "eval_fast"


def seeds(name):
    for line in open(os.path.join(ROOT, "eval/seeds.txt")):
        if line.startswith(name + ":"):
            return [int(x) for x in line.split(":")[1].split()]
    raise KeyError(name)


def step_of(path):
    m = re.search(r"_(\d{9})\.safetensors$", path)
    return int(m.group(1)) if m else None  # final file has no step suffix


def jobs(ckpts):
    cfg = yaml.safe_load(open(os.path.join(ROOT, "eval/prompts.yaml")))
    ft = cfg["fast_track"]
    main = [(s, p) for s in ("studio", "new_scenes", "other_instruments") for p in cfg["sets"][s]]
    plain = cfg["sets"]["plain_word"]
    out = []
    # strength 0 once (no LoRA); identical for every checkpoint
    for sset, p in main:
        for sd in seeds(ft["seeds"]):
            out.append((None, 0.0, sset, p, sd))
    for ck in ckpts:
        for st in [s for s in ft["strengths"] if s > 0]:
            for sset, p in main:
                for sd in seeds(ft["seeds"]):
                    out.append((ck, st, sset, p, sd))
        for st in [s for s in plain["strengths"] if s > 0]:
            for p in plain["prompts"]:
                for sd in seeds(plain["seeds"]):
                    out.append((ck, st, "plain_word", p, sd))
    return out


def fname(ck, st, p, sd):
    tag = "base" if ck is None else f"{os.path.splitext(os.path.basename(ck))[0]}_x{st:.1f}"
    return os.path.join(OUT, tag, f"{p['id']}_s{sd}.png")


def main(ckpts):
    todo = [j for j in jobs(ckpts) if not os.path.exists(fname(j[0], j[1], j[3], j[4]))]
    print(f"{len(todo)} images to generate", flush=True)
    if not todo:
        return
    f = Flux3("base", fp8=True)
    prompts = sorted({j[3]["prompt"] for j in todo})
    emb = dict(zip(prompts, f.encode(prompts)))
    f.load_denoiser()
    for ck, st, sset, p, sd in todo:
        f.set_lora(ck, st)
        file = fname(ck, st, p, sd)
        f.generate_logged(emb[p["prompt"]], sd, file, p["prompt"], experiment=EXP,
                          lora=ck, lora_strength=st,
                          extra=dict(prompt_id=p["id"], prompt_set=sset, posture_prompt=bool(p.get("posture")),
                                     checkpoint_step=None if ck is None else step_of(ck)))
        print(os.path.relpath(file, ROOT), flush=True)


if __name__ == "__main__":
    main([os.path.abspath(c) for c in sys.argv[1:]])
