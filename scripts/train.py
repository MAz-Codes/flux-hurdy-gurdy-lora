"""Run ai-toolkit on a config with a fixed training seed.

Usage (repo root, .venv-aitk): python scripts/train.py configs/lora.yaml [--steps N] [--name NAME]
Sets Python, numpy and torch seeds from meta.training_seed, optionally overrides the step
count and run name (used for the 100-step smoke run), writes the effective config to
output/<name>/config_effective.yaml, then hands over to ai-toolkit's run.py.
"""
import argparse, os, random, runpy, sys
import numpy as np
import torch
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AITK = os.path.join(ROOT, "third_party", "ai-toolkit")

ap = argparse.ArgumentParser()
ap.add_argument("config")
ap.add_argument("--steps", type=int)
ap.add_argument("--name")
ap.add_argument("--resolution", type=int)
ap.add_argument("--rank", type=int)
a = ap.parse_args()

cfg = yaml.safe_load(open(a.config))
proc = cfg["config"]["process"][0]
if a.name:
    cfg["config"]["name"] = cfg["meta"]["name"] = a.name
if a.steps:
    proc["train"]["steps"] = a.steps
if a.resolution:
    proc["datasets"][0]["resolution"] = [a.resolution]
if a.rank:
    proc["network"]["linear"] = proc["network"]["linear_alpha"] = a.rank
name = cfg["config"]["name"]

seed = int(cfg["meta"]["training_seed"])
random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
os.environ["PYTHONHASHSEED"] = str(seed)

os.chdir(ROOT)
os.environ.setdefault("MODELS_PATH", os.path.join(ROOT, ".aitk-models"))
out_dir = os.path.join(proc["training_folder"], name)
os.makedirs(out_dir, exist_ok=True)
eff = os.path.join(out_dir, "config_effective.yaml")
yaml.safe_dump(cfg, open(eff, "w"), sort_keys=False)
print(f"training seed {seed}; effective config {eff}", flush=True)

sys.path.insert(0, AITK)
sys.argv = [os.path.join(AITK, "run.py"), eff]
runpy.run_path(sys.argv[0], run_name="__main__")
