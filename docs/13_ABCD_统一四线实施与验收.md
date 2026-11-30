# ABCD 四线统一实施路线、实验决策和自验清单

## 1. 一个科研主线，四个可单独验证的假设
主选题：**Geometry-Grounded Visual Evidence Generation for Metric Object Reconstruction from Sparse Indoor Images**。Qwen 做语义观测与可学习推理；三维几何优化提供度量、可辨识、反馈，而不是让网络直接生成厘米。四线不是四套全量模型：
- A: 生成式语义证据+户型先验的逆问题。先重建语义 cuboid/墙门窗，尺度锚与相机作为显变量。相对于 VGGT、MASt3R/MapAnything、SceneAligner、直接 Qwen 等，着重目标尺寸而非漂亮 mesh。
- B: Qwen 从真实观测生成/选择证据，目标轴 Schur complement 信息+校准可靠性。与随机、置信排序、最大残差、固定全选、Qwen 直接选择、SpatialStack/Seeing Is Not Measuring 等对比。
- C: Qwen 读取拟合视图的残差叠图，提议有限离散关联编辑，优化器重估参数，独立 guard 接受；与多重初始化、确定性枚举、self-refine、no-guard、GCA/SpatialSpeak 等对比。
- D: Qwen 学会在原图画有语义的关键点/轴线和透明标注层。研究像素正确性与跨视角三维一致性；SketchVLM/ViLaSR/Qwen-Image 2.1等强对照。先 vector 主线，native raster 分支是独立实验，不以生成图漂亮当成功。
A/D 有直接且可测的输出；B/C 是在共有逆问题之上的模型机制；可先做 B+D 主论文，A/C 为支撑；只有独立实验充分时才拆稿。

## 2. 核心信息流（完整运行架构）
```text
租房 RGB 原图/户型/文案
  ├── 数据审计：房间、instance grouping、是否同真实家具、EXIF/FOV/尺度锚
  ├── SAM3 mask/LSD 图线/深度点图/户型 OCR → 初始 q, K, pose, plan transform
  ├── D: Qwen original_pixel JSON / native RGBA → decode→verified candidate
  └── B: Qwen candidate semantic / visibility / reliability + Schur info selection
                      ↓
 A: 鲁棒最小二乘 min_{q,pose,K,plan} ∑ whitened rho(r)
                      ↓
 C: residual overlay→Qwen 提议有限 association edits→solver→independent guard
                      ↓
     最终 3D 可编辑参数、原照片标注、尺寸区间、abstention 及证据来源
     independent test：不参与 inference、selection、tuning
```
A 独立对比固定 B/D oracle or classical evidence；B 固定 A 和 D 候选池；C 固定 A/B/D 起点预算；D 独立标注评测并固定后端评估其收益。四个机制不相互偷用 GT。

## 3. 已执行的 P0 与边界（实际结果）
原 ABC 的 9 个测试、5 种方法两份历史 run 保留；新 D 合成诊断使用 2 个 cuboid、4 相机点位（2 candidate + guard + test）、带 metric plan、近似相机先验。固定 seed42，目标像素噪声3px，候选预算14。D 的 oracle 是程序 z-buffer 标签而非 Qwen。

|标注输入|后端|size MAPE|held-out 白化 Huber loss|fit factors|rank|
|---|---|---:|---:|---:|---:|
|oracle_renderer|B|0.613%|0.2091|22|2|
|noisy|B|0.977%|0.1354|22|2|
|corrupt|B|2.540%|0.9716|22|2|
|verified_corrupt|B|2.540%|0.9716|22|2|
|verified_corrupt|C|1.559%|0.3752|22|2|

|变体|图|point MAE px|PCK@5 all GT recall|edge endpoint MAE px|off-mark changed fraction|
|---|---|---:|---:|---:|---:|
|oracle_renderer|v0|0.000|1.000|0.000|0.000|
|oracle_renderer|v1|0.000|1.000|0.000|0.000|
|noisy|v0|3.199|0.900|2.912|0.000|
|noisy|v1|3.072|0.769|3.873|0.000|
|corrupt|v0|82.836|0.500|2.912|0.000|
|corrupt|v1|59.171|0.538|3.873|0.000|
|verified_corrupt|v0|82.836|0.500|2.912|0.000|
|verified_corrupt|v1|59.171|0.538|3.873|0.000|

解释：pixel verification 未修复仍位于真实边缘上的语义交换（corrupt 与 verified_corrupt 相同）；独立 C 纠正改善这次 held-out 和 MAPE，但仍不等于真实数据或统计显著。无噪 oracle 的 held-out 并非必然最佳（相机/plan 先验含噪）。零 off-mark 来自确定性合成的自检，不是 Qwen-Image 性能。实际图在 results/P0_ABCD_rendered/{variant}/v0_overlay.png；完整 factor、配置、run.json 可审查。本结果只验证管道、指标、保护策略，相对值绝不能视为论文成绩。

## 4. 四线阶段门禁 / 明确不由用户逐项检验
|阶段|本包状态|进入下一阶段条件|
|---|---|---|
|S0 选题、文献、任务定义|完成规划、原文链接、直接/相关对照表|逐篇 paper 表格与 commit 在执行时确认|
|S1 数学/代码框架、P0 CPU|已实现并自测，D 合成链路与历史 ABC|检查测试日志、REVIEW manifest、结果与 SHA|
|S2 真值公开数据+checkpoint|待执行；未下载模型及公开数据全量|数据 license/split、单位和像素坐标契约、最小 forward/backward|
|S3 baseline faithful|待执行|官方结果/差距解释；原文指标与统一对比独立|
|S4 P1 frozen common|待执行|同 backbone、信息等级、数据、预算、测试冻结|
|S5 P2 训练/跨域|待执行|与 P1 不同场景的 held-out、三 seed、CI/失败|
|S6 写稿|提纲、拟主张、图表计划已写|实测数据支持/可证伪；无提升则收窄结论|
不需要用户逐项验收；执行 Agent 自动更新 REVIEW, log, config, code commit。正式训练须有资源和环境许可；这不是让用户检验。当前工作交付完整方案和可执行框架，非正式科研结果。

## 5. 推荐里程碑
第 1 周：数据和模型契约，公开场景+原论文复现优先；A 的相机/户型先用 oracle 做难度诊断，D 先零样本向量/SketchVLM/Qwen-Image。
第 2–3 周：真实数据 pipeline 和 D-vector SFT、B 的置信校准，最强 classical 以及 Qwen 直接尺寸 baseline；输出 D standalone 与 A dimension metrics。
第 4–5 周：D 连续几何头、B 信息选择、C 反馈校正等预算消融。P1 失败集中分析并做独立 validation。
之后：P2 扩大公开训练数据/真实尺量，视 native raster 是否有效择优投入 flow LoRA/GRPO。时间是规划，不是保证。先证实前沿论文未解决特定 benchmark：尤其尺度、缺失/遮挡、同一实例对应、生成标注的可靠性，然后确定投稿（CVPR/ICCV/ECCV、ICLR/NeurIPS 等场次以实际征稿为准）。

## 6. 拟论文图表
Fig1 真实问题+错误的生成边，清晰显示 D vector 与 native raster；Fig2 四模块与独立 guard/test；Fig3 尺度不可辨识 vs metric plan；Fig4 B info gain/semantic confidence 与性能；Fig5 C 逐回合修复/错误拒绝；Fig6 D 原图对齐+多视角一致性与三维可视化。Table1 A 全条件，Table2 D 语义标注与 generation preservation，Table3 B 固定池/预算，Table4 C fixed attempts，Table5 A/B/C/D 模块 ablation，Table6 failure/coverage/reliability/memory。先写空表标题字段，不填虚假结果。
