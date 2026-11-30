#!/usr/bin/env bash
# Resume the CV-Bench image parquet download on lf2.
# The JSONL annotation files are already present; the image-bearing parquet files
# are NOT, so no VLM evaluation can run until this finishes.
set -euo pipefail
source /tmp/geofactor-venv/bin/activate
export HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER:-0}"
python - <<'PY'
from huggingface_hub import snapshot_download
p = snapshot_download(
    repo_id="nyu-visionx/CV-Bench",
    repo_type="dataset",
    local_dir="/tmp/data/CV-Bench",
    allow_patterns=["*.parquet"],
    max_workers=2,
)
print("CVBENCH_PARQUET_DONE", p, flush=True)
PY
