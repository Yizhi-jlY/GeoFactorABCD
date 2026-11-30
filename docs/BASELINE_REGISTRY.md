# Baseline 登记表（2026-11-30 23:20 复核）

规则：本表只写**已核实**的事。未打开的论文写"未打开"，未下载的权重写"未下载"，
探测失败（404/401）写"探测失败"，不写"不存在"。每行给出可复查的命令或 API 结果。
`L0`=只读论文；`L1`=官方代码可运行未对齐原表；`L2`=官方代码+权重+原设置对齐；
`L3`=L2+统一数据/预算公平对照。当前所有外部方法均为 **L0**。

## 0. 主干模型（B/D 训练与比较）

`probe` = HF API `https://huggingface.co/api/models/<id>?blobs=true` 实测（2026-11-30，lf2）。

| 模型 | 架构（config.json 实测） | 权重 | 许可 | 状态 |
|---|---|---:|---|---|
| Qwen2.5-VL-7B-Instruct | `Qwen2_5_VLForConditionalGeneration` | 15.4 GB | apache-2.0 | 未下载（排队） |
| **Qwen3-VL-4B-Instruct** | `Qwen3VLForConditionalGeneration` | 8.9 GB | apache-2.0 | **已下载并完成零样本验收**（下表） |
| Qwen3-VL-4B-Thinking | `Qwen3VLForConditionalGeneration` | 8.3 GB | apache-2.0 | 未下载 |
| Qwen3-VL-8B-Instruct | `Qwen3VLForConditionalGeneration` | 16.3 GB | apache-2.0 | 未下载 |
| Qwen3.5-4B（B 主训练主干） | `Qwen3_5ForConditionalGeneration`（含 `vision_config`） | 8.7 GB | apache-2.0 | 未下载 |
| Qwen3.5-9B（扩展主干） | `Qwen3_5ForConditionalGeneration`（含 `vision_config`） | 18.0 GB | apache-2.0 | 未下载 |
| Qwen3.6-35B-A3B | `Qwen3_5MoeForConditionalGeneration`（MoE，含 `vision_config`） | 67.0 GB | apache-2.0 | 未下载 |
| Qwen3.8-27B | `Qwen3_5ForConditionalGeneration`（含 `vision_config`） | 51.7 GB | apache-2.0 | 未下载 |

合计其余约 **185 GB**。实测速率 hf-mirror 单流约 1–2.2 MB/s，全量需 25–45 h；按优先级串行，
未启动的不标为运行中。`transformers 5.24.1` 已含 `qwen3_5` / `qwen3_5_moe` / `qwen2_5_vl` 映射；
Qwen3.5/3.6/3.8 的 `config.json` 均含 `vision_config`、`image_token_id`，可复用 `providers/qwen.py`
（processor 参数仍需逐模型核实）。

**Qwen3-VL-4B-Instruct 已核实证据**（此前登记的"下载中"已过期，现更正）：
- 权重落盘 `~/local/geofactor/models/Qwen3-VL-4B-Instruct-ebb281ec70b05090aa6165b016eac8ec08e71b17`，
  8.9 GB，两个 safetensors 的 SHA-256 见 `results/P1_qwen_lf2/env/checkpoint.json`，含 `VERIFIED_REVISION`。
- lf2 RTX 4090 + BF16 + torch 2.6.0+cu124：单图 1.66 s、B 标签 smoke 9.69 s / 10–10 契约通过、
  峰值显存 8.56 GiB（`results/P1_qwen_lf2/smoke/report.json`）。
- 四场景 B 标签：4/4 JSON 可解析、3/4 完整契约通过；3 个可配对场景 MAPE 20.997%→19.992%
  （`results/P1_qwen_lf2/b/summary.json`）。seed 1203 漏标，另两景排除全部候选。
- D 线零样本：9/9 JSON 可解析、7/8 视角契约通过、**PCK@5 召回 0/15、0 个因子通过像素验证**
  （ABCD 仓 `results/P1_qwen_lf2/d/report.json`）。这是**已完成并如实保留的负结果**。
- 本地与 lf2 各通过 27/37 项 CPU 单测。LoRA、SFT/RL、真实照片评测**未执行**。

## 1. A 线 Baseline

| 方法 | 官方实现（本轮核实） | 需要的信息 | 状态 |
|---|---|---|---|
| 类别尺寸中位数先验 | 本项目 `benchmark/baselines.py` | RGB + 类别 | **已运行**（12.23% MAPE / cover 配置 n=8） |
| 深度框初值（不解算） | 本项目 | 深度 + 掩膜 | **已运行**（15.37%） |
| 平面图 only | 本项目 | 户型图 | **已运行**（31.20%） |
| Qwen 直接尺寸预测 | 本项目 `scripts/qwen_direct.py` | RGB | 未运行（脚本就绪，未接入统一入口） |
| SAM3 | `facebookresearch/sam3`（OK） | RGB→mask | 未运行（权重未下载） |
| VGGT | `facebookresearch/vggt`（OK） | 多视图 RGB→点图/位姿 | 未运行 |
| MASt3R | `naver/mast3r`（OK） | 两视图 RGB→点图 | 未运行 |
| **MapAnything** | **`facebookresearch/map-anything`**（本轮核实，Apache-2.0 代码；权重 `facebook/map-anything` CC-BY-NC 4.0 / `facebook/map-anything-apache` Apache-2.0） | 多视图→度量点图，统一接口可跑 VGGT/DUSt3R/MASt3R/π³ | 仓库名已核实；**未下载/未运行**（此前探测 `OpenImagingLabs/…`、`bytedance/…` 404 属仓库名错误） |
| **SceneAligner** | **`Cornell-VAILab/SceneAligner`**（NeurIPS'26，MIT 代码；LoRA `jhcho99/SceneAligner` DINOv3 license；数据 `jhcho99/SceneAligner` 52 GB CC-BY-4.0） | 重建密度图↔户型图 2D 相似变换 | 仓库名已核实；**未下载/未运行**（此前 `Shanghai-AI-Laboratory/SceneAligner` 404 属仓库名错误） |
| **G²VLM** | **`InternRobotics/G2VLM`**（Apache-2.0；权重 `InternRobotics/G2VLM-2B-MoT`，基于 Qwen2-VL-2B） | RGB→3D 几何 + 空间推理 | 仓库名已核实；**未下载/未运行**（此前 `g2vlm/G2VLM` 404 属仓库名错误） |
| 单目度量深度 | `isl-org/ZoeDepth`（OK）、`DepthAnything/Depth-Anything-V2`（OK） | RGB→深度 | 未运行 |
| LocateAnything3D / HiSpatial / Seeing-Is-Not-Measuring / R3D | 未核实 | — | 未开始：需先定位官方实现 |

**A 线本轮机制结论（已运行）**：cover 单向轮廓残差在 n=8 上把 A 从 18.83% 降到 **14.92%**、
B 到 **14.70%**、C 到 **15.28%**（`_bench_cover/table.md`）；width 轴仍最差（19.16%）。
仍未超过 category_prior 12.23%，负结果保留。

**A 线多起点（本轮新增，负结果）**：固定 5 起点（yaw ±0.15、log-size ±0.10），按
**train loss** 选择（不使用 GT），test 8 景：单起点 14.895% → 多起点 **15.193%**
（反而 +0.30 pp）；`base` 起点 0/8 次被选中（yaw+ 4、yaw- 1、size+ 1、size- 2）。
结论：train loss 最小的收敛盆地不对应最小 MAPE，与"宽度轴残差系统偏置"一致，
不能靠多起点缓解。证据 `results/P1_multistart/multistart.json`；
额外预算为每景 5 次 fit，不宣称等预算。

## 2. B 线 Baseline

| 方法 | 状态 | 说明 |
|---|---|---|
| 随机证据选择 / 置信度排序 / 全部候选 / 几何信息量选择 | **已运行** | cover 配置：15.16 / 14.92 / 14.92 / 14.70% |
| Qwen 直接证据选择 | **已运行（零样本，4 场景）** | 见 §0；3/4 场景契约通过，MAPE 20.997%→19.992% |
| **conformal 校准 / 覆盖误差** | **完成（负结果）** | `scripts/run_calibration.py`，val 6 校准 / test 8 独立评估；见下 §2.1 |
| SpatialStack / SpatialScore-SpatialAgent / Think-with-3D / 3DThinker / Parsing-Visual-Latents / Ouroboros-Spatial / Spatial-Zero | 未开始 | 需逐篇核实官方实现与数据 |

### 2.1 split-conformal 校准实测（负结果，2026-11-30）

协议：val 6 景按轴绝对相对误差取 `alpha=0.1` 分位数（目标 90% 覆盖），
test 8 景独立评估；仅对 `uncertainty.identifiable=True` 的轴给有限区间，否则弃权。
权威产物 `results/P1_calibration/calibration.json` / `table.md`。

| method | 目标覆盖 | 实测覆盖 | gap | 弃权率 | MAPE 可辨识轴 | MAPE 弃权轴 | L/W/H 分位数 | 区间数 |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| A | 90 | 94.64 | 4.64 | 22.22 | 14.67 | 15.78 | 33.3 / 75.5 / 52.9 | 56/72 |
| B | 90 | 94.55 | 4.55 | 23.61 | 14.67 | 14.78 | 33.3 / 75.5 / 52.7 | 55/72 |
| C | 90 | 98.21 | 8.21 | 22.22 | 15.19 | 15.60 | **136.6** / 75.5 / 52.7 | 56/72 |
| C-reassoc | 90 | 94.55 | 4.55 | 23.61 | 14.67 | 14.79 | 33.3 / 75.5 / 52.7 | 55/72 |

**观察**：全部方法**过度覆盖**（区间偏保守），W 轴分位数 75.5% 使区间近乎无信息，
C 的 L 轴分位数 136.6% > 1（下界为负）说明其退化使分位数失效。
**关键负结果**：可辨识轴 MAPE（14.67–15.19%）与弃权轴 MAPE（14.78–15.78%）
**几乎相同**，即按 `uncertainty.identifiable` 弃权**没有带来 selective-risk 收益**。
**解释（待验证猜想）**：局部线性化秩判据抓到的是"数学不可辨识方向"，
而本合成集的主要误差来自残差系统偏置（宽度轴单侧观测），两者不是同一回事。
样本量小（6/8 景）、合成域，不得外推，也不构成 H2 被支持。

## 3. C 线 Baseline

| 方法 | 状态 | 说明 |
|---|---|---|
| 确定性枚举（单因子 `alternatives`） | **已实现并运行** | `feedback.repair` 默认 proposer；在无关联错误的 test 上无改善 |
| **实例重关联（复合编辑空间）** | **本轮新增，代码完成 + 3 项单测通过** | `feedback.reassociation_actions` / `repair_reassoc`；`run.py` 新增 `C-reassoc`；见 §3.1 |
| 多重初始化 | 本轮新增 `scripts/run_multistart.py` | **已运行（负结果）**：固定 5 起点、按 train loss 选择（不碰 GT），test 8 景单起点 14.895% → 多起点 15.193%，`base` 0/8 被选中；证据 `results/P1_multistart/multistart.json`（详见 §1） |
| Qwen Self-Refine / 等预算迭代优化 | 未运行 | 需权重；等预算对照以 `feedback_actions` 计数为准 |
| GCA / SpatialSpeak / DiG | 未开始 | 需逐篇核实 |

### 3.1 已修复的能力缺口（机制，非成绩宣称）

此前 `--swap-errors 2` 注入后 A/B/C 全部崩溃（175.71 / 180.15 / 188.65%），原因已定位：
`inject_swap` 在**一个视图**内交换两个 track 的全部观测（轮廓 + 反投影点），
而 `feedback.repair` 的编辑空间只能逐个翻转 silhouette 因子的 `object` 字段，无法撤销成对交换。
本轮新增的复合动作把一个视图下两个物体的 `silhouette`/`points`/`pixel`/`line` 因子**原子地**整体重绑定，
由独立 guard 损失门控（不施加 log-size 信赖域，因为真正的修复必然大幅移动尺寸估计；
每次尝试的 train/guard 损失与跳变都记入 `history` 供审计）。
`tests/test_reassoc.py` 三项已验证：复合动作精确恢复原绑定、不触碰物体级先验、guard 独立且可审计。

**实验数值（已完成，非成绩宣称）**：注入 1 处交换、cover 配置、n=8：
A 82.05% / B 64.94% / C 60.14% / **C-reassoc 50.28%**（较 C 改善 9.86 pp，
bootstrap 95% CI 30.28%–72.80%）。无错误 val（6 景）上接受率 **0.0**、MAPE 与 B 完全相同
（无误修）；等预算：11.88 次动作/景 vs 原 C 12.67 次/景。
**归因**：3 景改善、1 景恶化 −66.21 pp、2 景漏修、1 景选错 guard 视图 →
**部分修复、不显著，H3 未获支持**。逐场景表与机制见 `REVIEW/C_feedback/INDEX.md`。

## 4. D 线 Baseline

| 方法 | 状态 | 说明 |
|---|---|---|
| SAM3 + LSD 线段 | 未运行 | 权重未下载 |
| Qwen 原始坐标输出 | **已运行（零样本，负结果）** | `sketch/predict.py` 契约 7/8 视角通过，PCK@5 召回 0/15、0 个有效因子；见 §0 |
| Qwen 网格辅助定位 | 未实现 | 需 new prompt + 坐标反算 |
| SketchVLM / ViLaSR / Visual Sketchpad / PointRL / DiG / Thinking-with-Visual-Grounding / Pointing-at-Parts | 未开始 | 需逐篇核实 |
| **Qwen-Image-2.1 / 2.1-Turbo** | 未下载（30.859 / 30.262 GiB，§8） | **`other` = `qwen-research`**：Qwen Research License Agreement（2026-09-20），仅**非商业研究/评估**；商用须向 `model-business@notice.qwencloud.com` 单独申请；用其输出训练/微调并对外提供，须显著标注 `Built with Qwen` / `Improved using Qwen`；再分发须附协议全文、NOTICE 与修改声明；不得以 Qwen 作衍生品主名称；中国法律、杭州法院管辖 |
| **Qwen-Image-Edit-2511 / Qwen-Image-2512** | 未下载（53.756 / 53.742 GiB，§8） | **apache-2.0**。此前登记表把三者一并写成 `other` 属**登记错误，本轮更正**：这两个旧版本是宽松许可，商用可行，是 D 线生成式路线更稳妥的候选 |

## 5. 数据集（本轮 HF API 复核，lf2 实测）

| 数据集 | 正确 ID / 来源 | 规模 | 状态 |
|---|---|---|---|
| **CV-Bench** | `nyu-visionx/CV-Bench`，apache-2.0 | 标注 jsonl 2638 题（1.9 MB）+ 图像 parquet 405 MB | **Level-V 契约与首个零样本评测已完成**：20 题分层子集，Qwen3-VL-4B-Instruct accuracy **0.700**（随机基线 0.4225，19/20 解析成功），见 `results/S4_cvbench/qwen3vl_4b/report.json`。此前"141 MB 已下载"仅指 `.incomplete` 缓存，已更正；parquet 由 `deploy/download_cvbench.sh` 补齐，图像按 `deploy/build_cvbench_images.py` 精确解包（**全量 2638 张已解包完成**，2026-11-30 23:20 复核 `lf2:/tmp/data/CV-Bench/img`）。**该 accuracy 属 Level-V，不得与 MAPE 混排** |
| VSI-Bench | `nyu-visionx/VSI-Bench`（apache-2.0，§8 API 200） | **5.337 GiB / 10 文件** | 未下载（体积已实测）。注意：ReVSI 论文指出 VSI-Bench 的 3D 标注漂移与帧采样会使部分 GT 失效，选作 Level-V 基准前须评估 |
| MindCube | `MLL-Lab/MindCube`（mit；另有 `yinbq/MindCube`） | **0.600 GiB / 3 文件** | 未下载（体积已实测） |
| **ReVSI**（此前写作 "ReVSI-Bench"） | **官方 = `3dlg-hcvc/ReVSI`**（apache-2.0，ICML 2026；代码 `3dlg-hcvc/revsi`） | **4.539 GiB / 12 文件** | **官方对应关系已核实**；此前 `ReVSI/ReVSI-Bench` 401 属 id 错误；子集 16/32/64/all-frame；`sgp-bench/rev_sit_*`、`DreamMr/ReVSI` 为疑似第三方，不作官方入口。未下载/未运行 |
| **SpatialScore** | **官方 = `haoningwu/SpatialScore`**（CVPR 2026 Highlight，arXiv 2505.17012；代码 `haoningwu3639/SpatialScore`；训练语料 `haoningwu/SpatialCorpus`） | **14.726 GiB / 6 文件**（Corpus **68.580 GiB / 3 文件**） | **官方对应关系已核实**；约 5K 人工校验样本 / 30 任务，评测文件 `SpatialScore_benchmark.ndjson`；最终 accuracy 需 rule-based + GPT-OSS-20B 答案抽取，依赖 vllm 0.11 / torch 2.8 / 双 GPU。此前 `SpatialScore/SpatialScore` 401 属 id 错误；未下载/未运行 |
| ARKitScenes 3DOD | Apple 官方页面需同意条款后给下载脚本 | 1.6 TB（3DOD 子集较小） | 阻塞：需 license 同意；适配器已写并单测 |
| 3D-FRONT / 3D-FUTURE / Structured3D | 需申请（表单/邮件） | 数十 GB | 阻塞：需申请。SceneAligner 仓库含 Structured3D 的 LoRA，但不替代数据授权 |
| RefCOCO / + / g | 官方 `lichengunc/refer`（`refcoco.zip` / `refcoco+.zip` / `refcocog.zip`），图像需 MS-COCO train2014 | 未测 | **官方下载点已核实**；原 UNC 服务器 `bvisionweb1.cs.unc.edu` 已失效（官方 README 明示），需 web.archive 存档或第三方镜像；未下载、未核验完整性 |
| **PointArena** | **官方 = `PointArena/pointarena-data`**（arXiv 2505.09990；代码 `pointarena/pointarena`） | **1.155 GiB / 6 文件** | **数据契约已核实**：Point-Bench 982 个图像-指令对、5 类任务，统一 `[x,y]` 像素坐标输出，二值 mask 命中判定，zero-shot；与 D 线「原始像素坐标标注」直接相关。未下载/未运行 |

## 6. 统一实验基准分层（防止混排）

- **Level M（度量三维度量逆问题）**：主表指标为每轴相对误差 / MAPE（米）。
  当前只有程序化合成集；真实数据需 ARKitScenes 3DOD / 3D-FRONT，**授权阻塞**。
- **Level V（VLM 空间推理 VQA）**：主表指标为 accuracy。
  CV-Bench / VSI-Bench / MindCube 属此层；`geofactor/data/cvbench.py` 是唯一加载/抽取/评分入口，
  固定分层子集、统一 prompt 后缀、统一答案解析、统一评分，**且明确声明 `has_metric_gt=False`**。
- 两层**不得出现在同一排行榜**。CV-Bench 的 `target_size` 在 805/2638 条记录上是
  **像素面积**（实测样本值如 283.0），其余为 `null`；全部记录都**没有米制绝对尺寸、
  相机位姿、深度图或实例掩膜**，因此不能提供 Level-M 真值。
  数据审计：`results/S4_cvbench/dataset_audit.json`；契约检查：
  `results/S4_cvbench/contract_check/`（含 `subset_manifest.json` 与解包前的 `BLOCKED.json`，
  该阻塞已解除，文件保留作为状态历史）。首个 Level-V 实测：
  `results/S4_cvbench/qwen3vl_4b/report.json`（20 题，accuracy 0.700，随机 0.4225；
  2D/Count 0.400、2D/Relation 0.800、3D/Depth 0.800、3D/Distance 0.800；
  lf2 GPU 5，18.4 s，19/20 答案解析成功）。**样本量小，只是契约打通的首个 baseline，
  不构成论文成绩，也不代表任何外部论文的复现。**

## 7. 复现等级结论

当前外部方法**均为 L0**（只有类别先验/深度框/信息选择等本项目自实现方法已运行）。
Qwen3-VL-4B 的零样本推理是**本项目统一契约下的实测**，不构成任何外部论文的 L2 复现。

## 8. 只读注册表探测（2026-11-30，lf2）

脚本 `deploy/probe_hf_registry.py` 只调用 HF Hub REST API
`/api/{datasets,models}/<id>?blobs=true`：**不下载权重/数据、不运行任何模型、不宣称复现**。
权威证据 `results/registry_probe/hf_probe.json`（含 `probed_at_utc`，12/12 HTTP 200）。
体积为 `siblings[].size` 求和（GiB），许可取 `cardData.license` / `license_name` / `license_link`。

| kind | id | HTTP | license | n_files | GiB |
|---|---|---:|---|---:|---:|
| dataset | `nyu-visionx/CV-Bench` | 200 | apache-2.0 | 7 | 0.379 |
| dataset | `nyu-visionx/VSI-Bench` | 200 | apache-2.0 | 10 | 5.337 |
| dataset | `MLL-Lab/MindCube` | 200 | mit | 3 | 0.600 |
| dataset | `3dlg-hcvc/ReVSI` | 200 | apache-2.0 | 12 | 4.539 |
| dataset | `haoningwu/SpatialScore` | 200 | 未标注 | 6 | 14.726 |
| dataset | `haoningwu/SpatialCorpus` | 200 | 未标注 | 3 | 68.580 |
| dataset | `PointArena/pointarena-data` | 200 | 未标注 | 6 | 1.155 |
| model | `Qwen/Qwen-Image-2.1` | 200 | `other` / `qwen-research` | 28 | 30.859 |
| model | `Qwen/Qwen-Image-2.1-Turbo` | 200 | `other` / `qwen-research` | 32 | 30.262 |
| model | `Qwen/Qwen-Image-Edit-2511` | 200 | apache-2.0 | 35 | 53.756 |
| model | `Qwen/Qwen-Image-2512` | 200 | apache-2.0 | 30 | 53.742 |
| model | `Qwen/Qwen3-VL-4B-Instruct` | 200 | apache-2.0 | 14 | 8.277 |

### 8.1 官方入口核实（网页/论文，与上面的 API 事实分开记账）

- **ReVSI**：HF `3dlg-hcvc/ReVSI` 与 GitHub `3dlg-hcvc/revsi` 为同一官方发布
  （ICML 2026；论文 *ReVSI: Rebuilding Visual Spatial Intelligence Evaluation for
  Accurate Assessment of VLM 3D Reasoning*）。数据来自 ScanNet v2 / ScanNetPP /
  ARKitScenes / 3RScan / MultiScan，按 16/32/64/all-frame 帧预算嵌套子集发布。
  该论文同时指出 VSI-Bench 存在 3D 标注-视频漂移与帧采样不可观测两类失效，
  **这直接影响本项目 Level-V 基准的选择**，登记为待评估风险，不作为已解决项。
- **SpatialScore**：`haoningwu/SpatialScore` 同时是 HF 数据集与代码/模型仓
  （CVPR 2026 Highlight，arXiv 2505.17012），配套 `haoningwu/SpatialCorpus`
  （331K SFT 样本）与 SpatialAgent。最终 accuracy 由 rule-based + GPT-OSS-20B
  答案抽取合成，因此不能只用本项目 `cvbench-1.0` 的答案解析器直接套用。
- **PointArena**：`PointArena/pointarena-data`（arXiv 2505.09990），
  Point-Bench 982 对、5 类任务、统一 `[x,y]` 像素坐标 + mask 命中二值判定、
  zero-shot。与 D 线「Qwen 原始像素坐标 → 因子」同构，是**契约层**可对齐的
  外部对照，但仍需下载与运行，当前仅到「契约已核实」。
- **RefCOCO 系列**：官方入口为 `lichengunc/refer`；原 UNC 下载服务器已失效，
  官方 README 指向 issue 与存档。MS-COCO train2014 图像需另行获取。

### 8.2 许可结论（更正 §4 的过期/错误登记）

`Qwen-Image-2.1` 与 `Qwen-Image-2.1-Turbo` 的 `other` 已被核实为
**Qwen Research License Agreement**（发布日 2026-09-20，非商业研究/评估专用），
不是 Apache-2.0；而 `Qwen-Image-Edit-2511` 与 `Qwen-Image-2512` 经 API 实测为
**apache-2.0**。此前把三者一并登记为「许可 `other`，需先读条款」是错误，本轮更正。
条款要点：商用须单独申请；用输出训练/微调须标注 `Built with Qwen` /
`Improved using Qwen`；再分发须附协议全文、NOTICE 与修改声明；不得用 Qwen 作
衍生品主名称；适用中国法律、杭州法院专属管辖。**该审阅只到「条款已读并登记」，
不等于法务意见，也不启动任何下载或生成式实验。**

### 8.3 仍未完成

近 12 篇空间推理论文（SpatialStack、Think-with-3D、3DThinker 等）原文**未打开**，
官方实现**未核实**，仍为 L0 未开始；本轮只核实了 ReVSI / SpatialScore /
PointArena / RefCOCO 的官方入口。所有上述数据集与权重**未下载、未运行**，
不得据 API 200 推断「已就绪」。
