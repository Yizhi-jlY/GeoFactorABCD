#!/usr/bin/env bash
# Formal full CV-Bench evaluation (Level-V) with the already-downloaded
# Qwen3-VL-4B-Instruct. Uses ALL 2638 questions (--per-task 9999 >= any group).
# Contract is unchanged: same loader, prompt suffix, parser and scorer.
# Picks the least-used GPU so as not to disturb other jobs; model runs locally,
# no image is uploaded anywhere.
set -u
GPU=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits \
      | sort -t, -k2 -n | head -1 | cut -d, -f1 | tr -d ' ')
export CUDA_VISIBLE_DEVICES="$GPU"
MODEL="$HOME/local/geofactor/models/Qwen3-VL-4B-Instruct-ebb281ec70b05090aa6165b016eac8ec08e71b17"
OUT="$HOME/Desktop/GeoFactorABC/results/S4_cvbench/qwen3vl_4b_full"
mkdir -p "$OUT"
echo "GPU=$GPU MODEL=$MODEL OUT=$OUT START $(date -u +%FT%TZ)"
cd "$HOME/Desktop/GeoFactorABC"
/tmp/geofactor-venv/bin/python scripts/run_cvbench_eval.py \
  --data-root /tmp/data/CV-Bench \
  --out "$OUT" \
  --model "$MODEL" \
  --per-task 9999 \
  --seed 42 \
  --max-pixels 307200 \
  --local-files-only
echo "CVBENCH_FULL_DONE rc=$? $(date -u +%FT%TZ)"
