#!/usr/bin/env bash
# Provision the GeoFactor-ABC environment on a Linux GPU host.
# Usage: bash deploy/setup_server.sh [--with-model Qwen/Qwen3-VL-4B-Instruct]
set -euo pipefail
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="${GEOFAC_VENV:-$HOME/.venvs/geofactor}"
MODEL="${1:-}"

echo "== uv =="
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

echo "== venv: $VENV =="
uv venv "$VENV" --python 3.11 --clear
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
  uv pip install --python "$PY" "huggingface_hub[cli]"
  "$VENV/bin/huggingface-cli" download "$MODEL" --local-dir "$HOME/models/$(basename "$MODEL")" || true
fi

cat <<MSG

Done.
  python : $PY
  tests  : $PY -m unittest discover -s tests -v
  P0     : $PY -m geofactor.run --method all --out results/p0_local
  dashboard: $PY REVIEW/_project_dashboard/start_dashboard.py
MSG
