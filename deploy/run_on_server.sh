#!/usr/bin/env bash
# One-shot P1 reproduction on the server (CPU pipeline + optional Qwen evidence run).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${GEOFAC_PY:-$HOME/.venvs/geofactor/bin/python}"
DATA="${GEOFAC_DATA:-$HOME/geofactor_data}"
mkdir -p "$DATA"
cd "$ROOT"
"$PY" -m unittest discover -s tests -v
"$PY" scripts/build_dataset.py --out "$DATA/dataset" --train 10 --val 6 --test 8
"$PY" scripts/run_benchmark.py --dataset "$DATA/dataset" --out "${1:-results/p1_server}"
echo "results in ${1:-results/p1_server}"
