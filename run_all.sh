#!/usr/bin/env bash
# Full VertebraDiff study on one 16 GB GPU (the paper used an RTX A4000 on RunPod). Resumable: re-run after any interruption.
#   bash run_all.sh      (budget protocol used in the paper: 5 folds x 2 seeds, 5k diffusion steps)
set -euo pipefail
cd "$(dirname "$0")"
export VD_ROOT="$PWD"
mkdir -p logs
pip install -q -r requirements.txt 2>&1 | tail -2
[ -f data/raw/verse_datasets_age_sex.xlsx ] || python src/download_data.py --with-verse20 2>&1 | tee logs/01_download.log
W=${PREP_WORKERS:-3}   # whole-body VerSe20 scans: >3 workers exceed a 31 GB container (OOM)
[ -f data/processed/masks.npy ] || python src/preprocess.py --workers "$W" 2>&1 | tee logs/02_preprocess.log
ARGS="--diff-steps ${DIFF_STEPS:-5000} --gan-steps 6000 --epochs ${EPOCHS:-30} --seeds ${SEEDS:-2} --boot 1000"
python src/run_experiments.py --stage all $ARGS 2>&1 | tee logs/03_experiments.log
python src/export_bundle.py 2>&1 | tee logs/04_export.log
echo "ALL_DONE"
