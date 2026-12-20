# Source this in every shell that runs project scripts.
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# Machine-specific settings (for example HF_HOME, where the Hugging Face token lives) go in
# scripts/env.local.sh, which is not committed.
[ -f "$PROJECT_DIR/scripts/env.local.sh" ] && source "$PROJECT_DIR/scripts/env.local.sh"
export HF_HUB_CACHE="$PROJECT_DIR/.hf-cache"      # weights inside the project
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
source "$PROJECT_DIR/${FLUX_VENV:-.venv-train}/bin/activate"   # FLUX_VENV=.venv-aitk for training
