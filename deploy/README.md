# 服务器部署（lf2）

| 项目 | 源码目录 | 本地看板 |
|---|---|---|
| GeoFactorABC | `~/Desktop/GeoFactorABC` | `http://127.0.0.1:8765/` |
| GeoFactorABCD | `~/Desktop/GeoFactorABCD` | `http://127.0.0.1:8766/` |

## 环境、数据和权重

lf2 的 `~/local` 挂载在本地 XFS，家目录挂载在网络存储。当前运行使用 `~/local/geofactor/venv`，依赖版本见 P1 看板的运行记录。两个源码目录的脚本各自从所在仓库导入 `geofactor`。重新为单一仓库创建环境时，可用 `GEOFAC_VENV` 指定本地磁盘上的独立目录。

```bash
ROOT="$HOME/local/geofactor"
PY="$ROOT/venv/bin/python"
DATASET="$ROOT/data/p1-server"
REV=ebb281ec70b05090aa6165b016eac8ec08e71b17
MODEL="$ROOT/models/Qwen3-VL-4B-Instruct-$REV"
test "$(cat "$MODEL/VERIFIED_REVISION")" = "$REV"
```

`p1-server` 是固定种子的受控合成集，划分为 train 6 / val 4 / test 4。生成参数为 `scripts/build_dataset.py --train 6 --val 4 --test 4 --n-objects 3 --n-views 4`，需要为输出另选一个目录。GPU pilot 使用 test 的 1200–1203 四个场景。权重和数据都保存在本地磁盘。

## GPU 复跑

以下命令按顺序执行。先查看 3 号卡的可用显存。当次运行使用一张卡并按顺序释放模型。程序要求每个输出目录为首次使用，`mktemp` 为复跑生成新目录。

```bash
nvidia-smi -i 3 --query-gpu=index,name,memory.free,utilization.gpu --format=csv
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=3 HF_HUB_OFFLINE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
RUN=$(mktemp -d "$ROOT/runs/qwen3vl-repro.XXXXXXXX")

cd ~/Desktop/GeoFactorABC
"$PY" scripts/qwen_smoke.py --scene "$DATASET/test/s1200" \
  --model "$MODEL" --revision "$REV" --out "$RUN/smoke"
"$PY" scripts/run_qwen_evidence.py --dataset "$DATASET" --limit 4 \
  --model "$MODEL" --revision "$REV" --out "$RUN/abc-b"

cd ~/Desktop/GeoFactorABCD
"$PY" scripts/run_qwen_evidence.py --dataset "$DATASET" --limit 4 --config configs/p0_abcd.json \
  --model "$MODEL" --revision "$REV" --out "$RUN/abcd-b"
"$PY" scripts/run_d_line.py --dataset "$DATASET" --limit 4 \
  --model "$MODEL" --revision "$REV" --out "$RUN/abcd-d"
```

## 只读看板

lf2 上现有的 `dash_abc` 和 `dash_abcd` tmux 会话分别提供两个看板。需要从本机查看时，可在 SSH 中转发两个本地端口。

```bash
ssh -N -L 8765:127.0.0.1:8765 -L 8766:127.0.0.1:8766 lf2
```

看板使用 loopback 地址，模型读取服务器本地合成图像。
