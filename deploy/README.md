# 服务器部署（lf2）

两个项目在服务器上的固定位置：

| 项目 | 路径 | 看板（仅 localhost） |
|---|---|---|
| GeoFactorABCD | `~/Desktop/GeoFactorABCD` | `http://127.0.0.1:8766/` |
| GeoFactorABCDD | `~/Desktop/GeoFactorABCDD` | `http://127.0.0.1:8766/` |

## 1. 环境

`$HOME` 是网络存储（`storage:/home`），解包 PyTorch 这类大 wheel 会慢到不可用，
因此把虚拟环境放在**本地磁盘**：

```bash
bash deploy/setup_server.sh          # 自动选择 /tmp/geofactor-venv（本地 ext4）
source /tmp/geofactor-venv/bin/activate
```

若想放回 home，设置 `GEOFAC_VENV=$HOME/.venvs/geofactor` 再执行（会慢很多）。

## 2. 数据与模型

```bash
export HF_ENDPOINT=https://hf-mirror.com   # 直连 huggingface.co 很慢
export HF_HOME=/tmp/hf
python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download("Qwen/Qwen3-VL-4B-Instruct", local_dir="/tmp/models/Qwen3-VL-4B-Instruct")
PY
```

模型放 `/tmp/models`（本地盘）。若 `/tmp` 会被清理，请改到大容量本地挂载点。

## 3. 跑实验

```bash
cd ~/Desktop/GeoFactorABCD
python -m unittest discover -s tests -v
python scripts/build_dataset.py --out /tmp/data/dataset --train 10 --val 6 --test 8
python scripts/run_benchmark.py --dataset /tmp/data/dataset --out results/P1_server
python scripts/qwen_smoke.py --scene /tmp/data/dataset/test/s1200 \
       --model /tmp/models/Qwen3-VL-4B-Instruct --out results/qwen_smoke
```

`--model` 既可用本地路径，也可用 HF id（需网络）。

## 4. 看板常驻

```bash
# 不要用 nohup 脱离进程管理；用 tmux
tmux new -d -s dash_abc "cd ~/Desktop/GeoFactorABCD && python3 REVIEW/_project_dashboard/start_dashboard.py"
tmux new -d -s dash_abcd "cd ~/Desktop/GeoFactorABCDD && python3 REVIEW/_project_dashboard/start_dashboard.py --port 8766"
```

或 systemd 用户单元（`deploy/systemd/geofactor-dashboard.service`）：

```bash
mkdir -p ~/.config/systemd/user
cp deploy/systemd/geofactor-dashboard.service ~/.config/systemd/user/
systemctl --user daemon-reload && systemctl --user enable --now geofactor-dashboard
loginctl enable-linger $USER     # 允许未登录时运行
```

只绑定 `127.0.0.1`；如需外部访问，用 SSH 端口转发（`ssh -L 8766:127.0.0.1:8766 lf2`），
不要监听 `0.0.0.0`，也不要把房源照片上传到任何第三方。

## 5. GPU 选择

服务器 8×RTX 4090（48G）常被其他任务占用，运行前看：

```bash
nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv
CUDA_VISIBLE_DEVICES=3 python scripts/qwen_smoke.py ...
```

4B bf16 推理约需 9–10 GB；LoRA 微调（r=8，640×480）约 12–14 GB。
