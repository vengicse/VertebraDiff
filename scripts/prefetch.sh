#!/usr/bin/env bash
# Parallel download of the VerSe zips (aria2, 16 connections each) before run_all.sh.
# Files land under their final names only when complete, so download_data.py's "exists" check stays safe.
set -euo pipefail
cd "$(dirname "$0")/.."
Z=data/raw/zips; mkdir -p $Z data/raw/verse
command -v aria2c >/dev/null || apt-get install -y -qq aria2 >/dev/null
L=$(mktemp)
for f in dataset-verse19training.zip dataset-verse19validation.zip dataset-verse19test.zip \
         dataset-verse20training.zip; do
  [ -f "data/raw/verse/.${f%.zip}.done" ] && continue
  [ -f "$Z/$f" ] && [ ! -f "$Z/.part/$f.aria2" ] && [ ! -f "$Z/.part/$f" ] && continue
  printf '%s\n  out=%s\n' "https://s3.bonescreen.de/public/VerSe-complete/$f" "$f" >> "$L"
done
mkdir -p $Z/.part
[ -s "$L" ] && aria2c -i "$L" -d $Z/.part -j 3 -x 16 -s 16 -k 8M -c --file-allocation=none \
  --max-tries=20 --retry-wait=10 --summary-interval=300 --console-log-level=warn
for f in $Z/.part/*.zip; do [ -e "$f" ] && [ ! -e "$f.aria2" ] && mv "$f" $Z/; done
echo PREFETCH_DONE
