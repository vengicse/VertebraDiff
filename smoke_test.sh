#!/usr/bin/env bash
# CPU/GPU code-path test on procedural toy data (minutes). Outputs under _smoke/ are NOT results.
set -euo pipefail
cd "$(dirname "$0")"
export VD_ROOT="$PWD/_smoke" VD_DDIM_STEPS=3 VD_FOLDS=2 VD_DIFF_BS=8 VD_WORKERS=0
mkdir -p "$VD_ROOT"
python src/preprocess.py --smoke
python src/run_experiments.py --stage all --diff-steps 30 --gan-steps 30 --epochs 1 --seeds 1 --boot 50
