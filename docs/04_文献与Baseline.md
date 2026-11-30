# 文献调研与 Baseline 复现档案（2026-11-30）
检索范围：CVPR/ICCV/ECCV/NeurIPS/ICLR/ICML 2015–2026、arXiv 近两年；关键词 floorplan localization, metric 3D reconstruction, object-oriented cuboid, spatial VLM, observability/Fisher information, geometry feedback。来源优先论文、作者官方代码。未能完整获取所有 PDF（若 arXiv HTML 报错，使用摘要及官方 repo）；NOT_REPORTED 表示本轮未核实，非断言论文未报告。未复现数值；严禁用原文数值冒充统一条件。
## 核心文献卡（优先级 P1）
### 1. SceneAligner · NeurIPS 2026（A 最贴近）
论文 https://arxiv.org/abs/2605.22581 · 代码 https://github.com/Cornell-VAILab/SceneAligner · 项目 https://cornell-vailab.github.io/SceneAligner/
输入若干无姿态照片和 raster plan；先 π³ 或 VGGT 重建、GeoCalib gravity、投影 density map；用共享 encoder 学跨域对应；估计 2D similarity 使密度图落在户型。输出对齐云、相机位置，不直接输出家具尺寸。方法伪代码 reconstruction → gravity → 2D density → learned correspondence → Sim(2) → camera transforms。数据 C3 clean subset，scene_id 含内外/楼图；官方 test.csv/train.csv，π³ cached 测试。独立无重叠图集也能共注册。
|原文位置|任务与输入|指标/数值|忠实复现|
|---|---|---|---|
|Tables 1–2|C3 官方 cached reconstructions|定位/对应指标数值 NOT_REPORTED|evaluate_c3.py --c3_root C3 --recon_cache cache/test/reconstructions；预训练 DINOv3 对照 --checkpoint_dir pre-trained|
|Table 3|Structured3D perspective full，annotation_3d.json 绘 1cm/px 图，π³ 原始权重|Pos@.1m 3.5%、@.5m 37.5%、@1m 53.8%、角30°且1m 51.6%|evaluate_s3d.py --s3d_root S3D|
|官方 README 后续权重|20 epoch vs 论文10|4.7、44.3、59.7、58.0%|不同 checkpoint 单独报告，不能混为论文值|
C3 测试资源约58GB，cached 52GB，官方 README 说明完整 C3 427GB；split 精确 N 待读 CSV。输入分辨率等以固定 commit 为准。官方 demo.py --images path/to/photos --floorplan plan.jpg --output outputs/run；不要 --share。统一比较：同一输入→aligned points→同 mask OBB 和同锚；A 的贡献须超越纯配准。π³ 权重商用限制需审查。
### 2. SpatialLM · NeurIPS 2025（A 结构化模型）
论文 https://arxiv.org/abs/2506.07491 · 代码 https://github.com/manycore-research/SpatialLM
point cloud [N,3/6] → point encoder → LLM（小型 Qwen2.5 等）→ 墙门窗和 3D OBB 的程序/结构序列。训练集 12,328 场景/54,778 房间；不是 RGB→3D 直接法，输入云质量依赖外部模型。姿态与尺度需已约定。精读定位：论文 layout / object detection experiment，官方 README 的 Structured3D、ScanNet 两部分。N、训练 epoch、版本/参数完整以 PDF + checkpoint card 为准。公开代码曾修订门窗指标 bug，必须锁 commit（issue #88）。原文与官方后续值可能不同，不混用。ScanNet 18类 3D IoU F1@.25/.5；Structured3D 墙门窗 2D IoU F1@.25/.5。共同测试：从 A2/A3 同样预测点云输入，oracle cloud 仅诊断。
### 3. Seeing Is Not Measuring · 2026-09 arXiv（A/B/C 最近的反例）
https://arxiv.org/abs/2609.29073
Qwen3.5-4B + 单视角 3D 检测（WildDet3D 等）、metric depth 和确定性尺寸/距离/方向 solver，跨图用每帧 pose 将相机框架转换到共同世界。重点对照直接 VLM 与 scripted/tool agent、oracle detection。ReVSI 测量：摘要明确报告 abs distance MRA 0.46→0.74，relative distance 39.1→67.4%，relative direction 25.9→73.4%；object size 0.58→0.61，oracle box 0.97。说明几何工具不是尺寸瓶颈的充分解。原文表号、精确 subset N、摄像姿态来源/预算、作者代码待核；由此不得直接声称同一任务。原输入若给真姿态必须再设置 posed track；unposed track 给本文公开估计位姿。最重要：同 Qwen3.5-4B，same detector、same pixels，比较单视角选最佳→solve vs A/B 多观测融合和 C。
### 4. Geometrically-Constrained Agent (GCA) · CVPR 2026（B/C）
https://openaccess.thecvf.com/content/CVPR2026/html/Chen_Geometrically-Constrained_Agent_for_Spatial_Reasoning_CVPR_2026_paper.html
PDF https://openaccess.thecvf.com/content/CVPR2026/papers/Chen_Geometrically-Constrained_Agent_for_Spatial_Reasoning_CVPR_2026_paper.pdf
训练自由的 agent：VLM semantic analyst formalize C_task（参考系、目标）→生成受几何约束 tool call→执行。不同于本研究观测因素的自动编译和尺寸可观测性。原文 Table 2 component contributions（CoT→tool integration +4.2pp→KACG +1.9→visual feedback +1.4，formalize +7.5pp）；Figure 5 MMSI-Bench GLM/GPT/Gemini 比较，Gemini-2.5-Pro 36.9→55.0%。本轮未核实样本数/完整调用预算与代码版本；不要把增益与本文测量精度比较。复现 official 样本和 evaluator，再用相同 Qwen/工具/预算作 B/C formalize control。
### 5. SpatialStack · CVPR 2026（B 学习融合强基线）
https://openaccess.thecvf.com/content/CVPR2026/papers/Zhang_SpatialStack_Layered_Geometry-Language_Fusion_for_3D_VLM_Spatial_Reasoning_CVPR_2026_paper.pdf · https://github.com/jzh15/SpatialStack
多视图 RGB→VGGT 多层几何 token→轻量 merger→语言 decoder 多层 residual 融合；目标 spatial QA。官方 release Journey9ni/SpatialStack-Qwen3.5-4B，VGGT-1B 层[11,17,23]→语言层[0,1,2]，README 估计14GB；最大32帧/长度12800 为示例评估设置，锁 checkpoint & processor。官方原表完整数值 NOT_REPORTED。比较 direct QA 和相同图像上的尺寸 QA，若输入计划图是额外模态需单独 track。
### 6. SpatialSpeak · 2026-09 arXiv（C 重要前沿）
https://arxiv.org/abs/2609.33616 · https://yangcaoai.github.io/SpatialSpeak/
Stage I QA-Native reconstruction：标记像素的3D位置与 object center 问答监督；Stage II 空间 CoT + visual compensation，判断证据可靠性再修订。摘要 ReVSI 62.8、较最强比较+8.7pp，QA-RP使 CoT-VC 收益2.6→6.9pp。原表/代码、训练分割、预算未查全。C 必须证明关联修正优于 self-refinement，不以只回答QA的数值替代 OBB 尺寸。
### 7. VGGT · CVPR 2025 Best Paper（A 基础）
https://github.com/facebookresearch/vggt
多图→transformer points/depth/camera/tracks，输出典型 [B,N,H,W,3] world_points、extrinsics/intrinsics（以实际安装版本为准）；调整预处理后的 K，保留 crop 映射。模型 facebook/VGGT-1B；公开权重预测尺度不应当作实测。原文各几何 benchmark 单独复现，本文只评估统一房间 3D boxes；VGGT+同分割+OBB 是直接可实现控制。
### 8. MapAnything · 2025/26（A metric 几何）
https://github.com/facebookresearch/map-anything
多图可选标定、深度、pose → feed-forward metric 3D；官方 cam2world OpenCV [B,4,4]，本项目用 poses_from_c2w 转换。权重/数据/任务组合按 repo 锁定，不在 RGB-only 中偷偷给 GT depth。先 RGB-only，再同额外锚。
### 9. FisherRF · ECCV 2024（B 数学先例）
https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/02130.pdf
Fisher 信息用于 radiance field active-view selection/mapping，不是 VLM 候选约束和尺寸 nuisance Schur；数学参考及 view-selection 对照。严格区别主动拍新图与只选已有照片。原文结果/表号待核实。
### 10. FunFact · CVPR 2026（C 关系图）
https://funfact-scenegraph.github.io/
posed RGB-D → VLM part/category boxes，GroundingDINO+SAM 交叉验证，跨视角融合；二元关系候选+dual factor graph+belief propagation 输出置信。与 A/B/C 区别：已知 RGB-D pose，功能关系而非尺寸优化。只在 posed diagnostic track 比。
## 扩展文献与角色
|方向|文献、官方来源|可比较什么 / 限制|
|---|---|---|
|户型+照片|Rent3D CVPR15 https://www.cs.utoronto.ca/~fidler/projects/rent3D.html |215 套、1259照片，定位/平面；非家具尺量|
|同模态|Plan2Scene CVPR21 https://openaccess.thecvf.com/content/CVPR2021/html/Vidanapathirana_Plan2Scene_Converting_Floorplans_to_3D_Scenes_CVPR_2021_paper.html ; https://github.com/3dlg-hcvc/plan2scene|户型 mesh + sparse photos texture；外观不是尺寸 baseline|
|场景程序|SceneScript ECCV24 https://github.com/facebookresearch/scenescript|point cloud→结构化命令；checkpoints/数据许可|
|物体 SLAM|CubeSLAM T-RO19 https://arxiv.org/abs/1806.00557 ; https://github.com/shichaoy/cube_slam|cuboid BA，多连续帧与单目输入差异|
|户型 OCR/理解|FloorplanVLM preprint https://arxiv.org/abs/2602.06507|使用 Qwen2.5-VL 方向；作者代码待确认|
|raster→向量|Raster2Seq https://cornell-vailab.github.io/Raster2Seq/ |plan parsing；不解决照片尺度|
|foundation mask|SAM3 https://arxiv.org/abs/2511.16719 ; https://github.com/facebookresearch/sam3|text concept masks，image benchmarks LVIS/SA-Co/COCO，非度量|
|物体三维|SAM 3D Objects https://github.com/facebookresearch/sam-3d-objects|生成 mesh/姿态先验，非实测绝对大小|
|line|DeepLSD https://github.com/cvg/DeepLSD ; HAWP https://github.com/cherubicxn/hawp|线段候选；几何语义需 Qwen|
|metric depth|MoGe https://github.com/microsoft/MoGe|单图 metric 预测作估计 prior|
|3D language|Qwen-3D https://arxiv.org/abs/2608.02980 ; https://github.com/ll220/qwen3d |3D grounding/segmentation，区别 Qwen3.5|
|unified VLM|G²VLM CVPR26 https://openaccess.thecvf.com/content/CVPR2026/html/Hu_G2VLM_Geometry_Grounded_Vision_Language_Model_with_Unified_3D_Reconstruction_CVPR_2026_paper.html ; https://github.com/InternRobotics/G2VLM|统一重建与QA，原模型 Qwen2-VL-2B；同 task 比|
|metric maps|Map2Thought CVPR26 Findings https://openaccess.thecvf.com/content/CVPR2026F/html/Gao_Map2Thought_Explicit_3D_Spatial_Reasoning_via_Metric_Cognitive_Maps_CVPRF_2026_paper.html|metric cognitive map + deterministic reasoning|
|spatial model|Spatial-MLLM https://github.com/THU-SI/Spatial-MLLM|强 QA baseline|
|新预印本|RECONSPATIAL https://arxiv.org/abs/2611.02026 ; ReScene https://arxiv.org/abs/2606.28060|联合3D boxes/关系一致性；代码与发表状态待核|
|不确定性|SpatialUncertain https://arxiv.org/abs/2605.30557|无法回答样本/空间不确定性；指标需读原文|
|3D检测|LocateAnything3D https://nvlabs.github.io/LocateAnything3D/|直接3D grounding/bbox；代码状态待核；非自动全屋|
|Qwen 权重|https://huggingface.co/Qwen/Qwen3.5-4B ; https://huggingface.co/Qwen/Qwen3.5-9B ; https://github.com/huggingface/transformers/blob/main/docs/source/en/model_doc/qwen3_5.md|固定 revision，版本/processor 同模型一致|
## 原文忠实复现 → 统一比较
先锁每个 repo SHA 与 HF revision、数据 split/hash、模型卡与许可证，原论文任务记 official_run；禁止把 paper table 当本地跑分。后以统一 RGB/plan/evidence 数据契约，外部方法输出预测 OBB/QA 统一 evaluator。异构输入（GT cloud/pose/depth）单列 oracle/posed tracks。A 主表至少 Qwen-direct、category prior、VGGT、MapAnything、SceneAligner、SpatialLM/A；B/C 选 Qwen-direct、GCA-style、SpatialStack、Seeing Is Not Measuring-style、规则选择和枚举控制。仅当正式官方复现完成后使用论文真实名字，简化控制应标 “-style”。逐篇原文 PDF 完整表格、训练 split N、超参、权重版本、执行日志为本地 Agent 的 P1 gate；未获得字段已列为 NOT_REPORTED，不虚构。

## D 专项前沿
D 直接及邻近原文卡、官方源码与实验忠实复现对照见 [11](11_D_文献与Baseline.md)。
