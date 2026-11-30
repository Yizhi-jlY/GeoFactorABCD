#!/usr/bin/env bash
# Download all no-authorization public real-data benchmarks needed by the
# ABCD research lines. Runs on lf2 with local-disk storage and venv huggingface_hub.
# Each dataset is downloaded independently; a failure does NOT stop the others.
# Resume-safe: snapshot_download reuses completed blobs.
set -u

PY=/tmp/geofactor-venv/bin/python
ROOT=/tmp/data/public
LOGDIR=/tmp/gf_dl_logs
mkdir -p "$ROOT" "$LOGDIR"
# Use the mirror that already worked for the Qwen weights; unauthenticated
# direct huggingface.co throttles large dataset blobs to a near halt.
export HF_ENDPOINT=https://hf-mirror.com
export HF_HOME=/tmp/hf_dl_cache
export HF_HUB_DOWNLOAD_TIMEOUT=120
# xet backend stalls on the mirror; force classic HTTP range download.
export HF_HUB_DISABLE_XET=1
# Route through the reverse SSH tunnel to the user's working local proxy (7890).
# The session-injected 17992 proxy is stale; override it explicitly.
export http_proxy=http://127.0.0.1:7890
export https_proxy=http://127.0.0.1:7890
export HTTP_PROXY=http://127.0.0.1:7890
export HTTPS_PROXY=http://127.0.0.1:7890
export no_proxy=localhost,127.0.0.1,::1

# Priority order: small + metric-rich first, largest last.
DATASETS=(
  "MLL-Lab/MindCube"
  "PointArena/pointarena-data"
  "3dlg-hcvc/ReVSI"
  "nyu-visionx/VSI-Bench"
  "haoningwu/SpatialScore"
  "haoningwu/SpatialCorpus"
)

for DS in "${DATASETS[@]}"; do
  NAME=$(echo "$DS" | tr '/' '_')
  LOG="$LOGDIR/${NAME}.log"
  DONE="$LOGDIR/${NAME}.DONE"
  {
    echo "===== START $DS $(date -u +%FT%TZ) ====="
    "$PY" - "$DS" "$ROOT/$NAME" <<'PYEOF'
import sys
from huggingface_hub import snapshot_download
repo, dest = sys.argv[1], sys.argv[2]
p = snapshot_download(repo_id=repo, repo_type="dataset", local_dir=dest,
                      max_workers=4, resume_download=True)
print("SNAPSHOT_OK", p)
PYEOF
    rc=$?
    if [ $rc -eq 0 ]; then echo "DONE_OK $DS $(date -u +%FT%TZ)"; else echo "DONE_FAIL rc=$rc $DS"; fi
    du -sh "$ROOT/$NAME" 2>/dev/null
  } > "$LOG" 2>&1
  if grep -q "DONE_OK" "$LOG"; then echo "$DS" >> "$DONE"; fi
  echo "[$(date -u +%FT%TZ)] finished $DS -> $LOG"
done

echo "ALL_PUBLIC_DATASETS_DONE $(date -u +%FT%TZ)"
printf '%s\n' "${DATASETS[@]}" > "$LOGDIR/_queue.txt"
