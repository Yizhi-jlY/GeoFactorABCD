# Baseline 登记表（2026-11-30）

规则：本表只写**已核实**的事。未打开的论文写"未打开"，未下载的权重写"未下载"，
探测失败（404/401）写"探测失败"，不写"不存在"。每行给出可复查的命令或 API 结果。

## 0. 主干模型（B/D 训练与比较）

`probe` = HF API `https://huggingface.co/api/models/<id>?blobs=true` 的实测结果（2026-11-30，服务器 lf2）。

| 模型 | 架构（config.json 实测） | 权重 | 许可 | 状态 |
|---|---|---:|---|---|
| Qwen2.5-VL-7B-Instruct | `Qwen2_5_VLForConditionalGeneration` | 15.4 GB | apache-2.0 | 未下载（排队） |
| **Qwen3-VL-4B-Instruct** | `Qwen3VLForConditionalGeneration` | 8.3 GB | apache-2.0 | **下载中**（`/tmp/models`，断点续传） |
| Qwen3-VL-4B-Thinking | `Qwen3VLForConditionalGeneration` | 8.3 GB | apache-2.0 | 未下载 |
| Qwen3-VL-8B-Instruct | `Qwen3VLForConditionalGeneration` | 16.3 GB | apache-2.0 | 未下载 |
| Qwen3.5-4B（B 主训练主干） | `Qwen3_5ForConditionalGeneration`（含 `vision_config`） | 8.7 GB | apache-2.0 | 未下载 |
| Qwen3.5-9B（扩展主干） | `Qwen3_5ForConditionalGeneration`（含 `vision_config`） | 18.0 GB | apache-2.0 | 未下载 |
| Qwen3.6-35B-A3B | `Qwen3_5MoeForConditionalGeneration`（MoE，含 `vision_config`） | 67.0 GB | apache-2.0 | 未下载 |
| Qwen3.8-27B | `Qwen3_5ForConditionalGeneration`（含 `vision_config`） | 51.7 GB | apache-2.0 | 未下载 |

合计约 **193.7 GB**。实测下载速率：hf-mirror 单流约 1–2.2 MB/s（CV-Bench 数据实测 131 MB/min），
因此全量下载约需 25–45 小时；必须按优先级串行，不能并行铺开。

实测补充：`transformers 5.24.1` 已包含 `qwen3_5`、`qwen3_5_moe`、`qwen2_5_vl` 的 config/model 映射；
`Qwen3.5-4B/9B` 与 `Qwen3.6/3.8` 的 `config.json` 均含 `vision_config`、`image_token_id`，
即**都是多模态模型**，可直接复用 `providers/qwen.py` 的图像接口（仍需逐模型核实 processor 参数）。

## 1. A 线 Baseline

| 方法 | 官方实现（GitHub API 实测） | 需要的信息 | 状态 |
|---|---|---|---|
| 类别尺寸中位数先验 | 本项目 `benchmark/baselines.py` | RGB + 类别 | **已运行**（12.2% MAPE / 8 场景） |
| 深度框初值（不解算） | 本项目 | 深度 + 掩膜 | **已运行**（15.4%） |
| 平面图 only | 本项目 | 户型图 | **已运行**（31.2%，含 `plan_only_predict` 的简化假设） |
| Qwen 直接尺寸预测 | 本项目 `scripts/qwen_direct.py` | RGB | 未运行（权重未就绪） |
| SAM3 | `facebookresearch/sam3`（OK，12.4k★，2026-11-17 更新） | RGB→mask | 未运行（权重未下载） |
| VGGT | `facebookresearch/vggt`（OK，14.7k★） | 多视图 RGB→点图/位姿 | 未运行 |
| MASt3R | `naver/mast3r`（OK，3.2k★） | 两视图 RGB→点图 | 未运行 |
| MapAnything | 探测的 `OpenImagingLabs/…`、`bytedance/MapAnything` **404**（仓库名待核实） | 多视图→度量点图 | 阻塞：官方仓库名未核实 |
| SceneAligner | 探测的 `Shanghai-AI-Laboratory/SceneAligner` **404** | 重建+户型对齐 | 阻塞：官方仓库名未核实 |
| G²VLM | 探测的 `g2vlm/G2VLM` **404** | RGB→3D 场景 | 阻塞：官方仓库名未核实 |
| 单目度量深度 | `isl-org/ZoeDepth`（OK）、`DepthAnything/Depth-Anything-V2`（OK）、`nianticlabs/manydepth`（OK） | RGB→深度 | 未运行 |
| LocateAnything3D / HiSpatial / Seeing-Is-Not-Measuring / R3D | 未核实 | — | 未开始：需先定位官方实现 |

## 2. B 线 Baseline

| 方法 | 状态 | 说明 |
|---|---|---|
| 随机证据选择 | **已运行**（18.8%，8 场景） | `B-random` |
| 置信度排序 | **已运行**（18.8%） | `B-confidence` |
| 全部候选 | **已运行**（A，18.8%；等价于不选择） | — |
| 几何信息量选择（Schur/logdet 贪心） | **已运行**（19.1%） | `evidence.select(mode="information")` |
| Qwen 直接证据选择 | 未运行 | 需权重；`providers/qwen.label_scene` 已实现并单测 |
| SpatialStack / SpatialScore-SpatialAgent / Think-with-3D / 3DThinker / Parsing-Visual-Latents / Ouroboros-Spatial / Spatial-Zero | 未开始 | 需逐篇核实官方实现与数据 |

## 3. C 线 Baseline

| 方法 | 状态 | 说明 |
|---|---|---|
| 确定性枚举（穷举备选） | **已实现**（`feedback.repair` 的默认 proposer 即枚举） | 在无关联错误的 test 上无改善 |
| 多重初始化 | 未运行 | 需在 `solve` 外层加多起点（接口已具备，未接入实验） |
| Qwen Self-Refine | 未运行 | 需权重 |
| 等预算迭代优化 | 未运行 | 需与枚举同预算对照 |
| GCA / SpatialSpeak / DiG | 未开始 | 需逐篇核实 |

**已得到的 C 线负结果**：注入 2 处跨视图实例交换后，A/B/C 全部崩溃（MAPE 175%–189%），
C 未修复。原因：`feedback.repair` 的编辑空间当前只有"平面角点配对"，**没有实例重关联**。

## 4. D 线 Baseline

| 方法 | 状态 | 说明 |
|---|---|---|
| SAM3 + LSD 线段 | 未运行 | 权重未下载；`providers/lines.py` 为 OpenCV LSD 封装 |
| Qwen 原始坐标输出 | 未运行 | `sketch/predict.py` 已实现契约校验 |
| Qwen 网格辅助定位 | 未实现 | 需 new prompt + 坐标反算 |
| SketchVLM / ViLaSR / Visual Sketchpad / PointRL / DiG / Thinking-with-Visual-Grounding / Pointing-at-Parts | 未开始 | 需逐篇核实 |
| Qwen-Image-2.1 / 2.1-Turbo / Edit-2511 | 未下载（许可 `other`，需先读条款） | 生成式路线 |

## 5. 数据集

| 数据集 | 来源与许可（实测） | 规模 | 状态 |
|---|---|---|---|
| CV-Bench | `nyu-visionx/CV-Bench`，apache-2.0，HF | 141 MB 已落盘 | **已下载**（`/tmp/data/CV-Bench`） |
| VSI-Bench | `nyu-visionx/VSI-Bench`，apache-2.0 | 视频，未测体积 | 未下载 |
| MindCube | `MLL-Lab/MindCube`，mit | 未测 | 未下载 |
| ReVSI-Bench | `ReVSI/ReVSI-Bench` 探测 **401**（可能受限或 id 有误） | — | 阻塞：需正确 repo id / 授权 |
| SpatialScore | `SpatialScore/SpatialScore` 探测 **401** | — | 阻塞：同上 |
| ARKitScenes | Apple 官方页面需同意条款后给下载脚本 | 1.6 TB（3DOD 子集较小） | 阻塞：需 license 同意；适配器已写并单测 |
| 3D-FRONT / 3D-FUTURE | 需申请 | 数十 GB | 阻塞：需申请 |
| Structured3D | 需申请 | 数十 GB | 阻塞：需申请 |
| RefCOCO 系列 | 需从原发布方下载图像 | 大 | 未开始 |
| PointArena | 未核实 | — | 未开始 |

## 6. 复现等级标注（防止把"借鉴思想"说成"复现官方"）

- `L0`：只读论文，未运行任何官方代码。
- `L1`：官方代码可运行，但未对齐原文表格。
- `L2`：官方代码 + 官方权重 + 原文设置，表格数值在可解释误差内。
- `L3`：L2 + 我们的统一数据/预算下的公平对照。

当前所有外部方法均为 **L0**（只有类别先验/深度框/信息选择是本项目自实现并已运行）。
