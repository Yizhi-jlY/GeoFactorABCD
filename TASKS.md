# 任务清单（滚动更新，2026-11-30 23:00）

状态定义：`完成`=有可复查的运行证据；`运行中`=进程存在且有日志；`未开始`；
`阻塞`=需要外部条件（授权/仓库名/资源），写明具体原因。**未运行成功不标完成。**

## S1 复核与审计

| 任务 | 状态 | 证据 |
|---|---|---|
| 重跑 P0，核对历史数值 | 完成 | 与 `results/P0_synthetic/run.json` 逐项一致 |
| 两仓共享模块一致性 | 完成 | `scripts/sync_shared.py --check`（含本轮新增文件） |
| 单位/坐标系/相似变换方向审计 | 完成 | `REVIEW/AUDIT_2026_11_30` §3 |
| ARKitScenes 适配器泄漏修复 | 完成 | `tests/test_data.py::TestNoLeakage`（3 项） |
| A/B/C 劣于初值的机制定位 | 完成 | 消融表（`_diag_abc`、`_diag_cover2`） |
| 轮廓内缩偏置修正（cover 单向残差） | **完成（全量 n=8）** | A 18.83→14.92、B 19.09→14.70、C 20.93→15.28（`_bench_cover/table.md`）；仍劣于 category_prior 12.23% |
| D 零样本失败原因定位 | **完成（负结果）** | ABCD `results/P1_qwen_lf2/d/report.json`：PCK@5 0/15、0 个有效像素因子 |
| 三处 404 / 两处 401 阻塞项核实 | 完成 | `docs/BASELINE_REGISTRY.md` §1/§5（官方仓库名与正确 HF id） |
| CV-Bench 下载状态审计纠正 | 完成 | `results/S4_cvbench/dataset_audit.json`（此前 141 MB 仅 `.incomplete`） |

## S2 数据

| 任务 | 状态 | 阻塞/证据 |
|---|---|---|
| CV-Bench 标注 jsonl | 完成 | 2638 题，两个文件 SHA-256 已记录 |
| CV-Bench 图像 parquet | 完成 | 405 MB，`deploy/download_cvbench.sh` |
| CV-Bench 图像解包 | 完成 | 2638 张，`deploy/build_cvbench_images.py` 精确按 `filename` 落盘 |
| Level-V 统一契约与评测入口 | 完成 | `geofactor/data/cvbench.py`（`cvbench-1.0`）+ 5 项契约测试 |
| VSI-Bench / MindCube | 未开始 | 正确 HF id 已核实，体积未测，排队 |
| ReVSI-Bench / SpatialScore | 部分 | 候选 HF id 已列出（`3dlg-hcvc/ReVSI`、`haoningwu/SpatialScore` 等），**官方对应关系未核实** |
| ARKitScenes 3DOD | 阻塞 | 需 Apple 条款同意；适配器已完成并单测 |
| 3D-FRONT / 3D-FUTURE / Structured3D | 阻塞 | 需申请（表单/邮件） |
| RefCOCO / PointArena | 未开始 | `PointArena/pointarena-data` id 已核实 |

## S3 Baseline

| 任务 | 状态 | 证据 |
|---|---|---|
| 类别先验 / 深度框 / 平面 only / 随机 / 置信 / 信息选择 | 完成 | 本项目实现，已运行 |
| Qwen3-VL-4B-Instruct 权重 | **完成** | 8.9 GB，两个 safetensors SHA-256 校验，含 `VERIFIED_REVISION` |
| Qwen 零样本 B 标签 | **完成（含负结果）** | 4/4 JSON、3/4 完整契约；3 景 MAPE 20.997%→19.992% |
| Qwen 零样本 D 标注 | **完成（负结果）** | 9/9 JSON、7/8 视角契约、PCK@5 0/15 |
| **Level-V Qwen 零样本（CV-Bench）** | **完成** | 20 题 accuracy 0.700（随机 0.4225），`results/S4_cvbench/qwen3vl_4b/` |
| Qwen 直接尺寸预测 | 未开始 | 脚本就绪，未接入统一入口 |
| 其余主干权重（Qwen2.5-VL-7B / 3-VL-8B / 3.5 / 3.6 / 3.8） | 未开始 | 合计约 185 GB，需排队 |
| SAM3 / VGGT / MASt3R / ZoeDepth / DepthAnythingV2 | 未开始 | 仓库已核实，权重未下载 |
| MapAnything / SceneAligner / G²VLM | 未开始 | 404 已定位为仓库名错误，官方仓库已核实，权重未下载 |
| 近 12 篇空间推理论文（SpatialStack 等） | 未开始 | L0 |

## S4 真实数据基准

| 任务 | 状态 |
|---|---|
| 单场景端到端（合成） | 完成 |
| **Level-V 统一基准（契约 + 数据审计 + 首个 baseline）** | **完成** |
| Level-M 10 场景 / 50–100 场景（真实） | 阻塞：ARKitScenes / 3D-FRONT 授权 |
| 多设置（RGB-only / +户型 / +深度 / 已知位姿） | 合成链路上已实现 4 种因子开关 |
| Level-M 与 Level-V 分层禁止混排 | 完成（写入 `REVIEW/S4_real_data/INDEX.md`） |

## S5 四条线方法

| 任务 | 状态 | 证据 |
|---|---|---|
| A：观测模型偏置修正 | 完成（负结果保留） | cover 全量，仍劣于简单基线 |
| A：多起点初始化 | **完成（负结果）** | 14.895%→15.193%，`base` 0/8 被选中，`results/P1_multistart/` |
| B：置信度校准（conformal/覆盖误差） | **完成（负结果）** | 目标 90% 实测 94.55–98.21%（过度覆盖）；可辨识轴与弃权轴 MAPE 几乎相同，`results/P1_calibration/` |
| B：SFT / RL（可验证奖励） | 未开始 | 等主干权重 |
| **C：实例重关联编辑空间** | **完成（代码 + 3 单测）** | `feedback.reassociation_actions` / `repair_reassoc` |
| C：swap 注入对照实验 | **完成（部分修复、不显著）** | C 60.14%→C-reassoc 50.28%，CI 30.28–72.80% 重叠；`_bench_swap_cover/` |
| C：等预算枚举对照 | 完成 | `C-reassoc` 11.88 次动作/景 vs 原 C 12.67 次/景，同 cfg 上限 |
| C-reassoc 无错误场景误报率 | 完成 | val 6 景接受率 **0.0**，MAPE 与 B 完全一致（无误修） |
| D：向量标注 → 因子 | **完成（负结果）** | 零样本 GPU 实测 + 本地契约复跑（`results/P1_d_mock_local/`） |
| D：图像生成路线 | 未开始 | Qwen-Image 许可 `other`，需先读条款 |

## S6 正式实验与论文

**未开始。** 前置：S2 数据授权、S3 权重、S5 机制验证。不得生成排行榜或论文结论。

## 基础设施

| 任务 | 状态 |
|---|---|
| lf2 GPU 环境（torch 2.6.0+cu124，8×4090） | 完成（`/tmp/geofactor-venv`，本地盘） |
| 服务器部署（两项目 + 看板 8765/8766） | 完成（本轮复核均返回 200） |
| GPU 队列/长任务（tmux 会话） | 完成 |
| **REVIEW/INDEX.md 唯一入口** | **完成（两仓）** |
| **正式实验矩阵与执行状态** | **完成（`docs/07_实验矩阵.md`）** |
| 权威登记表 / 交接记录 | 完成（`docs/BASELINE_REGISTRY.md`、`docs/AI_HANDOFF.md`） |
| GitHub 两仓 | 完成（本轮提交待推送） |
| 两仓单测 | 完成（ABC 38 项 / ABCD 45 项全通过） |
| 可恢复任务状态 | 部分（tmux + 日志；缺 checkpoint 级恢复） |
