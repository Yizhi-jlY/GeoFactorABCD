# 任务清单（滚动更新，2026-11-30 23:40）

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
| **过期登记纠正（本轮）** | **完成** | 「提交待推送」→已推送；「多起点待运行」→已运行；「CV-Bench 全量解包仍在后台」→实测 2638 张已完成；Qwen-Image 许可按版本更正 |

## S2 数据

| 任务 | 状态 | 阻塞/证据 |
|---|---|---|
| CV-Bench 标注 jsonl | 完成 | 2638 题，两个文件 SHA-256 已记录 |
| CV-Bench 图像 parquet | 完成 | 405 MB，`deploy/download_cvbench.sh` |
| CV-Bench 图像解包 | 完成 | **2638 张已全量落盘**（本轮复核 `lf2:/tmp/data/CV-Bench/img`） |
| Level-V 统一契约与评测入口 | 完成 | `geofactor/data/cvbench.py`（`cvbench-1.0`）+ 5 项契约测试 |
| **R3D-Bench（`facebook/r3d-bench`）** | **下载完成（4/4 parquet）** | `lf2:/tmp/data/public/facebook_r3d-bench`：QA 2950 题/57 序列、GT bbox 82M、seg 31M、mesh 217M；CC-BY-NC-4.0。不含 RGB 帧（来自 ADT，需另行授权） |
| **R3D 真实尺寸 GT 审计（已纠错）** | **完成** | **2026-12-01 纠错**：此前把 `meshes.metric_scale_*` 当物体真实尺寸是错误的（190/190 三轴相同=SAM3D 重建 mesh 的各向同性缩放，非 GT）。依官方代码 `facebookresearch/r3d` 逐项核实，改用 `gt_bboxes.obb_aabb`（`[xmin,xmax,ymin,ymax,zmin,zmax]`，米）为真值来源，global_how_long 226/226、how_much_longer_dim 226/226 交叉验证。重生成 `results/S5_r3d_gt/gt_size_audit.json`（5532 实例/111 类，`r3dbench-1.1`，含 `correction_note`）；容积 GT=ADT 真实 GLB 2mm 体素功能容积；evaluation-only 无 train split。完整证据 `docs/papers/06_r3d_contract_verification.md` |
| **MindCube** | **下载完成 + 契约接入** | `lf2:/tmp/data/public/MLL-Lab_MindCube/data.zip` 615M，`/tmp/data/mindcube/data` 已解包 658M（1117 图组）；`geofactor/data/mindcube.py`（`mindcube-1.0`）+ 5 项单测；`scripts/run_mindcube_eval.py`。21K 题/1050 tinybench，MIT |
| VSI-Bench / ReVSI / PointArena | 排队下载中 | 体积 5.337 / 4.539 / 1.155 GiB（`results/registry_probe/hf_probe.json`）；tmux `dl_public` 队列 |
| SpatialScore / SpatialCorpus | 排队（带宽受限） | 14.726 / 68.58 GiB；当前代理 ~0.6–1 MB/s 需数十小时，未宣称已下载 |
| **ARKitScenes 3DOD** | **10 场景 + Qwen baseline 完成** | 官方脚本无需登录凭证，下载 10 场景（148 物体/13 类）。OBB 契约见 `docs/papers/07_arkitscenes_contract_verification.md`。GT 审计 `results/S6_arkit_real/gt_size_audit.json`（cabinet 1.02m/shelf 1.55m/chair 0.94m）。Qwen3-VL-4B 直接尺寸 baseline（`run_arkit_qwen_baseline.py`，仅 RGB+类别名，严格 GT 隔离）：`results/S6_arkit_real/qwen_direct/` MAPE **0.3618**（51/59 解析，within10 3.9%），失败分析 `FAILURE_ANALYSIS.md`；退化常数预测 10 项、类别跳过 8 项。样本小，Level-M 非论文主表 |
| 3D-FRONT / 3D-FUTURE / Structured3D | 阻塞 | 需申请（表单/邮件） |
| RefCOCO | 入口已核实 | `lichengunc/refer`（原 UNC 服务器已失效），未下载 |
| **本地真实房源数据接入** | **只读扫描完成** | `deploy/scan_realestate.py` → `C:/Users/JLY/Desktop/房屋/realestate_scan/{scene_manifest.json,board.html,MIN_HUMAN_ANNOTATION.json}`：71 套/729 图/77 特征/22 户型图尺寸标注；严格分层 provenance，无虚构 GT，业务图片未上传/未入库 |

## S3 Baseline

| 任务 | 状态 | 证据 |
|---|---|---|
| 类别先验 / 深度框 / 平面 only / 随机 / 置信 / 信息选择 | 完成 | 本项目实现，已运行 |
| Qwen3-VL-4B-Instruct 权重 | **完成** | 8.9 GB，两个 safetensors SHA-256 校验，含 `VERIFIED_REVISION` |
| Qwen 零样本 B 标签 | **完成（含负结果）** | 4/4 JSON、3/4 完整契约；3 景 MAPE 20.997%→19.992% |
| Qwen 零样本 D 标注 | **完成（负结果）** | 9/9 JSON、7/8 视角契约、PCK@5 0/15 |
| **Level-V Qwen 零样本（CV-Bench）** | **完成** | 20 题 accuracy 0.700（随机 0.4225），`results/S4_cvbench/qwen3vl_4b/` |
| **Level-V CV-Bench 正式全量评测** | **完成** | Qwen3-VL-4B，全 2638 题，`--per-task 9999` 契约不变；`results/S4_cvbench/qwen3vl_4b_full/{report.json,table.md,qwen_calls.jsonl}`：accuracy **0.8241**（随机 0.4180，2555/2638 解析），2D/Count 0.6891 / 2D/Relation 0.8292 / 3D/Depth 0.9417 / 3D/Distance 0.8783，2749.5 s。Level-V，不进 MAPE 主表 |
| **Level-V MindCube 小样本评测** | **完成** | Qwen3-VL-4B，tinybench 每类 8 题（16 题，多视角空间推理）；`results/S5_mindcube/qwen3vl_4b_tiny/` accuracy **0.4375**（随机 0.25，16/16 解析）。样本量小仅契约打通，Level-V 不进 MAPE 主表 |
| **近 5 篇空间推理论文精读（L0）** | **完成** | `docs/papers/01..05`：Seeing-Is-Not-Measuring、R3D、SpatialStack、PointRL、ViLaSR/SketchVLM；均为 L0 精读原文、未运行；官方入口记入 `BASELINE_REGISTRY.md` |
| Qwen 直接尺寸预测 | 未开始 | 脚本就绪，未接入统一入口 |
| 其余主干权重（Qwen2.5-VL-7B / 3-VL-8B / 3.5 / 3.6 / 3.8） | 未开始 | 合计约 185 GB，需排队 |
| SAM3 / VGGT / MASt3R / ZoeDepth / DepthAnythingV2 | 未开始 | 仓库已核实，权重未下载 |
| MapAnything / SceneAligner / G²VLM | 未开始 | 404 已定位为仓库名错误，官方仓库已核实，权重未下载 |
| 近 12 篇空间推理论文（SpatialStack 等） | 部分 | 本轮仅核实 ReVSI / SpatialScore / PointArena / RefCOCO 的**官方入口**；其余原文未打开、官方实现未核实，L0 未开始 |
| **HF 注册表只读探测（12 项）** | **完成** | `deploy/probe_hf_registry.py` + `results/registry_probe/hf_probe.json`，12/12 HTTP 200 |

## S4 真实数据基准

| 任务 | 状态 |
|---|---|
| 单场景端到端（合成） | 完成 |
| **Level-V 统一基准（契约 + 数据审计 + 首个 baseline）** | **完成** |
| Level-M 1 场景（真实） | **完成（ABC 端到端）** | ARKitScenes chair 场景（40753679，3 椅）严格 GT 分离端到端：`scripts/build_arkit_scene.py`（q0=Qwen/prior，GT 仅在 gt）+ `run_arkit_abc.py`；`results/S6_arkit_real/abc_chair/` 含 report/table/ANALYSIS/vis。A/B/C 均劣于初始（A 25.7% vs depth_box 13.9%/prior 9.4%），B 在 prior 初始化病态发散 253%，C 0 动作；oracle 定位，Level-M 非论文主表 |
| Level-M 10 场景 / 50–100 场景（真实） | 进行中：ARKitScenes 无需授权，按 video_id 渐进扩量；3D-FRONT 官方渠道失效 |
| 多设置（RGB-only / +户型 / +深度 / 已知位姿） | 合成链路上已实现 4 种因子开关 |
| Level-M 与 Level-V 分层禁止混排 | 完成（写入 `REVIEW/S4_real_data/INDEX.md`） |
| Level-V 基准可靠性风险登记 | 完成（ReVSI 论文指出 VSI-Bench 标注漂移/帧采样失效，`docs/BASELINE_REGISTRY.md` §8.1） |
| **R3D 数据契约官方核实** | **完成** | `docs/papers/06_r3d_contract_verification.md`：metric_scale 是 SAM3D 重建 mesh 缩放非 GT；obb_aabb=米制 ADT GT box（226/226 交叉验证）；容积=ADT GLB 2mm 体素功能容积；evaluation-only 无 train split。`r3dbench-1.1` + 4 项新单测 |
| **本地房源研究场景筛选（5-10 套）** | **完成** | `deploy/select_research_scenes.py` → `realestate_scan/{research_scenes.json,research_scenes_preview.html}`：71 套按六维度打分选 8 套；户型/尺度/多视角/家具/标注可达，独立 GT 全为 False（诚实声明无真值）；10 套能力矩阵；只读预览 |
| **需用户授权数据官方入口清单** | **完成** | `docs/DATA_ACCESS_ACTIONS.md`：ARKitScenes 3DOD（按 video_id 渐进下载）、ADT（CDN JSON + aria_dataset_downloader，1→3→10 序列）、3D-FRONT/FUTURE（天池已 404 + gated 镜像）、Structured3D（表单+ToU）、Qwen3.5 分片超时说明。授权链接不入库 |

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
| D：图像生成路线 | 未开始 | **许可条款已审阅并分版本登记**：`2.1`/`2.1-Turbo` = `qwen-research`（仅非商业研究）；`Edit-2511`/`2512` = apache-2.0；权重均未下载 |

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
| GitHub 两仓 | 完成（已推送，两仓本地与 `origin/main` 一致；最新提交以 `git log -1` 为准） |
| 两仓单测 | 完成（**ABC 65 项 / ABCD 72 项**全通过；本轮新增 r3dbench 4 + mindcube 5 + arkit_real 4 + arkit_scene 4 项） |
| **checkpoint 级恢复** | **完成**：`geofactor/checkpoint.py`（append-only jsonl + 原子 state + spec 指纹 + 崩溃半行原子压缩）、`tests/test_checkpoint.py`（5 项）、`scripts/run_benchmark.py --checkpoint-dir`；三阶段中断-恢复演示 `results/infra_checkpoint/recovery_check.json`（`rows_equal_excluding_elapsed: true`） |
