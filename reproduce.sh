#!/usr/bin/env bash
# Rebuild every table and figure from the committed logs and the LoRA checkpoints.
#
# Usage (repo root): ./reproduce.sh
# Needs: .venv-train (requirements.txt), the Base model (python scripts/download_models.py base,
# after accepting its licence on Hugging Face), and the two evaluated checkpoints in output/mzgurdy_r32/:
#   mzgurdy_r32_000001250.safetensors (the pick) and mzgurdy_r32.safetensors (step 1500).
# Images are not committed. The ones the figures use are regenerated from their records in
# experiments/generations.jsonl (about 1 minute each on an RTX 5080). The tables come from the scores
# already logged there; scripts/eval_generate.py, score_mechanism.py and eval_metrics.py embed rerun
# the full evaluation.
set -euo pipefail
cd "$(dirname "$0")"
source scripts/env.sh

echo "== 1/5 museum originals (CC0, official APIs) for the sources figure"
[ -f data/raw/met_89-4-1058_00.jpg ] || python scripts/fetch_museum.py

echo "== 2/5 figure images, regenerated from the log"
python scripts/regen_images.py --figures

echo "== 3/5 training loss"
python scripts/export_loss.py mzgurdy_r32

echo "== 4/5 tables"
python scripts/eval_metrics.py tables

echo "== 5/5 figures and README assets"
python scripts/make_figures.py

git status --short tables figures assets output/mzgurdy_r32/loss.csv
