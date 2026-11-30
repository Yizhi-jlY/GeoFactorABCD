# 任务清单（滚动更新，2026-11-30 22:40）

状态定义：`完成`=有可复查的运行证据；`运行中`=进程存在且有日志；`未开始`；
`阻塞`=需要外部条件（授权/仓库名/资源），写明具体原因。

## S1 复核与审计

| 任务 | 状态 | 证据 |
|---|---|---|
| 重跑 P0，核对历史数值 | 完成 | 与 `results/P0_synthetic/run.json` 逐项一致 |
| 两仓共享模块一致性 | 完成 | `scripts/sync_shared.py --check`（33 文件） |
| 单位/坐标系/相似变换方向审计 | 完成 | `REVIEW/AUDIT_2026_11_30` §3 |
| ARKitScenes 适配器泄漏修复 | 完成 | `tests/test_data.py::TestNoLeakage`（3 项） |
| A/B/C 劣于初值的机制定位 | 完成 | 消融表（`_diag_abc`、`_diag_cover2`） |
| 轮廓内缩偏置的修正（覆盖式残差） | 完成（单向证据，n=6） | width 24.8%→20.2%，整体 16.8%→16.3% |
| D 零样本失败原因定位 | 未开始（权重未就绪） | 判定链已实现：`d_factors`、PCK@5 |

## S2 数据

| 任务 | 状态 | 阻塞/证据 |
|---|---|---|
| CV-Bench | 完成（141 MB） | `/tmp/data/CV-Bench` |
| VSI-Bench | 未开始 | 视频体积未测，排队 |
| MindCube | 未开始 | 排队 |
| ReVSI-Bench / SpatialScore | 阻塞 | HF 401，需正确 id 或授权 |
| ARKitScenes 3DOD | 阻塞 | 需 Apple 条款同意；适配器已完成并单测 |
| 3D-FRONT / 3D-FUTURE / Structured3D | 阻塞 | 需申请（表单/邮件） |
| RefCOCO / PointArena | 未开始 | 需确认官方下载点 |

## S3 Baseline

| 任务 | 状态 |
|---|---|
| 类别先验 / 深度框 / 平面 only / 随机 / 置信 / 信息选择 | 完成（本项目实现，已运行） |
| Qwen3-VL-4B 权重 | 运行中（断点续传，约 8.3 GB） |
| Qwen 直接尺寸 / 证据选择 / D 标注 | 未开始（等权重） |
| Qwen2.5-VL-7B、Qwen3-VL-8B/Thinking、Qwen3.5-4B/9B、Qwen3.6、Qwen3.8 | 未开始（合计 194 GB，需排队 ~25–45 h） |
| SAM3 / VGGT / MASt3R / ZoeDepth / DepthAnythingV2 | 未开始（仓库已核实，权重未下载） |
| MapAnything / SceneAligner / G²VLM | 阻塞（GitHub 探测 404，官方仓库名待核实） |
| 近 12 篇空间推理论文（SpatialStack 等） | 未开始（L0） |

## S4 真实数据基准

| 任务 | 状态 |
|---|---|
| 单场景端到端（合成） | 完成 |
| 10 场景 / 50–100 场景（真实） | 阻塞：ARKitScenes 授权 |
| 多设置（RGB-only / +户型 / +深度 / 已知位姿） | 合成链路上已实现 4 种因子开关（`diagnose_abc` 的变体） |

## S5 四条线方法

| 任务 | 状态 |
|---|---|
| A：观测模型偏置修正 | 完成第一版（覆盖式残差 + 标定 σ），有效果但样本小 |
| A：多起点初始化 | 未开始（接口就绪） |
| B：置信度校准（conformal/ECE） | 代码完成，未在真实输出上运行 |
| B：SFT / RL（可验证奖励） | 未开始（等主干权重） |
| C：实例重关联编辑空间 | 未开始（当前是明确的能力缺口，已有负结果证据） |
| C：等预算枚举对照 | 未开始 |
| D：向量标注 → 因子 | 代码完成，未运行 |
| D：图像生成路线 | 未开始（Qwen-Image 许可为 `other`，需先读条款） |

## S6 正式实验与论文

未开始。前置：S2 数据授权、S3 权重，以及 S5 的机制验证。

## 基础设施

| 任务 | 状态 |
|---|---|
| lf2 GPU 环境（torch 2.6.0+cu124，8×4090） | 完成（`/tmp/geofactor-venv`，本地盘） |
| 服务器部署（两项目 + 看板 8765/8766） | 完成 |
| GPU 队列/长任务（tmux 会话） | 完成（`dl`、`dl_data`、`dash_abc`、`dash_abcd`） |
| 可恢复任务状态 | 部分（tmux + 日志；缺 checkpoint 级恢复） |
