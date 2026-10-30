#!/usr/bin/env bash
# One-shot environment setup for ActionInvert.
#   bash setup.sh            # full environment (torch + transformers + peft + trl)
#   bash setup.sh --minimal  # only what --quick-test (mock backend) needs
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
if [ ! -d .venv ]; then
  "$PY" -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate
pip install --upgrade pip >/dev/null
if [ "${1:-}" = "--minimal" ]; then
  pip install "numpy>=1.26" "scikit-learn>=1.4" "matplotlib>=3.8" "pydantic>=2.5" "torch>=2.2"
else
  pip install -r requirements.txt
  if python -c "import torch; raise SystemExit(0 if torch.cuda.is_available() else 1)"; then
    pip install "bitsandbytes>=0.43" || echo "[setup] bitsandbytes install failed; QLoRA disabled, LoRA in bf16 will be used"
  fi
fi
echo "[setup] done. Try:  python run_experiments.py --quick-test"
