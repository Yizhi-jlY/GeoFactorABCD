#!/usr/bin/env bash
# Level-V unified zero-shot evaluation on lf2. Picks the currently least-used GPU
# so this never competes with the user's other jobs.
set -euo pipefail
source /tmp/geofactor-venv/bin/activate
GPU=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits \
      | sort -t, -k2 -n | head -1 | cut -d, -f1 | tr -d ' ')
export CUDA_VISIBLE_DEVICES="$GPU"
MODEL="$HOME/local/geofactor/models/Qwen3-VL-4B-Instruct-ebb281ec70b05090aa6165b016eac8ec08e71b17"
cd "$HOME/Desktop/GeoFactorABC"
echo "CVBENCH_EVAL_GPU=$GPU MODEL=$MODEL" >&2
python scripts/run_cvbench_eval.py \
    --data-root /tmp/data/CV-Bench \
    --out "$HOME/Desktop/GeoFactorABC/results/S4_cvbench/qwen3vl_4b" \
    --model "$MODEL" --per-task 5 --seed 42 --max-pixels 307200
echo "CVBENCH_EVAL_DONE" >&2
