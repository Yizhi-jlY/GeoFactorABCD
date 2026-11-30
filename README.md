# GeoFactor-ABCD｜生成式几何证据 + 度量重建（A/B/C/D 四线）

主选题：**Geometry-Grounded Visual Evidence Generation for Metric Object Reconstruction from Sparse Indoor Images**。
Qwen 负责语义观测与可学习推理；三维几何优化提供度量、可辨识性、反馈，而不是让网络直接生成厘米。

| 线 | 问题 | 机制 |
|---|---|---|
| A | 广角、未知相机、单张尺度 | 语义 cuboid + 户型先验的逆问题，尺度锚与相机显式化 |
| B | 半截家具、错边、跨图重复 | Qwen 证据编译 + 目标轴 Schur 信息选择 + 校准可靠性 |
| C | 约束冲突、关联错误 | 残差叠图 → 有限离散编辑 → 优化器 → 独立 guard |
| D | 原图缺少可用标注 | Qwen 在**原始像素**画关键点/轴线/透明层，作为可验证提案 |

四线共享同一逆问题与同一套因子图；D 的输出恒为 proposal，未通过独立像素验证不得提升 rank。

## 快速开始（CPU）

```bash
python -m pip install -e .
python -m unittest discover -s tests -v            # 31 tests
python -m geofactor.run --method all --out results/p0_my_run
python -m geofactor.sketch.run --out results/p0_abcd_check   # D→A/B/C 合成链路
python REVIEW/_project_dashboard/start_dashboard.py
```

## P1 合成管线（与 ABC 共享，D 独立评测）

```bash
python scripts/build_dataset.py --out data/dataset --train 10 --val 6 --test 8
python scripts/run_benchmark.py --dataset data/dataset --out results/P1_abcd
python scripts/run_d_line.py --dataset data/dataset --out results/D_line --limit 4   # 需 GPU + Qwen-VL
```

D 线单独评测：关键点 PCK@5、端点 MAE、off-mark 改变比例，以及"验证通过的 D 提案"对下游尺寸误差的影响。

## GPU / 模型

```bash
bash deploy/setup_server.sh Qwen/Qwen3-VL-4B-Instruct
python scripts/build_d_sft.py --dataset data/dataset --out data/d_sft.jsonl
python scripts/train_qwen_sft.py data/d_sft.jsonl results/d_sft --model Qwen/Qwen3-VL-4B-Instruct --steps 20
```

## 目录

在 ABC 的模块之上新增：

| 路径 | 职责 |
|---|---|
| `geofactor/sketch/contract.py` | D 的严格向量契约（原始像素、corner ID、可见性） |
| `geofactor/sketch/compile.py` | 预测 → 候选因子（像素验证 ≠ 语义正确，双重记账） |
| `geofactor/sketch/predict.py` | Qwen-VL 标注入口（schema 修复只限格式，不造几何） |
| `geofactor/sketch/render.py` `layer_metrics.py` | 透明层合成、off-mark 保持指标 |
| `geofactor/sketch/metrics.py` | PCK、端点误差、三角化一致性 |
| `geofactor/sketch/torch_head.py` | 连续几何头（可选，独立实验） |
| `scripts/run_d_line.py` | D→A 下游实验（guard/test 视图不标注） |

其余模块（render/perception/plan/associate/compile_factors/benchmark/calibrate/providers）与 ABC 同源。

## 文档

[00 研究计划](docs/00_研究计划.md) · [01 A](docs/01_A_几何重建.md) · [02 B](docs/02_B_可观测性.md) · [03 C](docs/03_C_闭环校正.md) ·
[04 文献](docs/04_文献与Baseline.md) · [05 数据](docs/05_数据与协议.md) · [06 代码](docs/06_代码框架与接口.md) ·
[07 矩阵](docs/07_实验矩阵.md) · [09 复现](docs/09_原文复现任务书.md) · [10 D 标注](docs/10_D_几何标注生成.md) ·
[13 四线验收](docs/13_ABCD_统一四线实施与验收.md) · [AI_HANDOFF](docs/AI_HANDOFF.md) · [REVIEW](REVIEW/00_project/INDEX.md)

## 状态（诚实版）

- P0：ABC 9 + D 8 测试（原 17）→ 现 **31 tests**；D 合成链路数值与 `docs/13` 表一致（已复跑）。
- P1：受控合成集上 A/B/C 未超过深度初值/类别先验（见 `REVIEW/P1_abcd`），属**中性/负结果**，需真实公开数据与 Qwen 实跑。
- D：契约、编译、指标、Qwen 入口齐全；**未用训练后的 D 模型**报告精度，仅零样本 smoke 可跑。
- 未上传房源照片；模型仅本地加载。

## 引用

见 [CITATION.cff](CITATION.cff)。MIT。
