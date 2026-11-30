#!/usr/bin/env bash
# Provision a GeoFactor environment on a Linux GPU host.
# Usage: bash deploy/setup_server.sh [--with-model Qwen/Qwen3-VL-4B-Instruct]
set -euo pipefail
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -d "$HOME/local" ]]; then
  ENV_ROOT="$HOME/local/geofactor"
else
  ENV_ROOT="$HOME/.venvs"
fi
VENV="${GEOFAC_VENV:-$ENV_ROOT/venv-$(basename "$PROJECT_DIR")}"
case "${1:-}" in
  --with-model)
    MODEL="${2:?--with-model requires a model repository ID}"
    ;;
  *)
    MODEL="${1:-}"
    ;;
esac

echo "== uv =="
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

echo "== venv: $VENV =="
if [[ ! -x "$VENV/bin/python" ]]; then
  uv venv "$VENV" --python 3.11
fi
PY="$VENV/bin/python"
uv pip install --python "$PY" --index-url https://pypi.tuna.tsinghua.edu.cn/simple \
  torch==2.6.0 torchvision==0.21.0
uv pip install --python "$PY" -e "$PROJECT_DIR[gpu,serve]"

echo "== smoke =="
"$PY" - <<'PY'
import torch, numpy, scipy, cv2
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.device_count())
PY

if [ -n "$MODEL" ]; then
  echo "== model: $MODEL =="
  "$PY" - "$MODEL" "${GEOFAC_MODEL_REVISION:-}" "${GEOFAC_MODEL_ROOT:-$ENV_ROOT/models}" <<'PY'
from pathlib import Path
import sys
from huggingface_hub import snapshot_download

model, revision, model_root = sys.argv[1:]
name = model.rsplit("/", 1)[-1]
if revision:
    name += "-" + revision.replace("/", "_")
print(snapshot_download(model, revision=revision or None, local_dir=Path(model_root) / name))
PY
fi

cat <<MSG

Done.
  python : $PY
  tests  : $PY -m unittest discover -s tests -v
  P0     : $PY -m geofactor.run --method all --out results/p0_local
  dashboard: $PY REVIEW/_project_dashboard/start_dashboard.py
MSG
