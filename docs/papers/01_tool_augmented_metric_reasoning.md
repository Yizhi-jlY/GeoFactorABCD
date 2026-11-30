# 论文精读 01：Seeing Is Not Measuring（arXiv:2609.29073v1）

> 精读日期 2026-11-30。来源：arXiv HTML 全文（arxiv.org/html/2609.29073v1）。
> 与本项目关系：**最高相关**——直接回答 A 线"为什么联合优化/深度会让尺寸估计恶化"，
> 并给出 B/C/D 线可复用的 predictor-agnostic 工具框架与误差分解协议。

## 元数据
- 标题：Seeing Is Not Measuring: Tool-Augmented Metric Spatial Reasoning for Vision-Language Models
- 作者：Clemens Grange, Kai Glantz（Technical University of Munich）
- 时间：2026-09-24，arXiv:2609.29073v1 [cs.CV]
- 官方代码：**未在该文摘要/HTML 头部发现 GitHub 链接**（待核实；若确有则补录）。

## 核心结论（原文数值，直接引用）
- icient VLM **Qwen3.5-4B** + 几何工具，在 ReVSI-Bench 的 ARKitScenes 子集四类问题上：
  - absolute distance（401 题）：无工具 0.46 MRA → WildDet3D 工具 **0.74**；GT oracle **0.94**（几何天花板 0.94，编排仅损 0.03）。
  - object size（423 题）：无工具 0.58 → 最佳真实检测器 **0.61**（几乎无增益）；GT boxes 工具 **0.97**。
  - relative distance（215 题）：39.1% → **67.4%**。
  - relative direction（290 题）：低于随机 25.9%（chance 29.3%）→ **73.4%**；GT/脚本上限 80%。
- 关键洞察（与本项目 A 线一致）：**尺寸估计受检测器框边长限制**——工具在 GT 框上近精确（0.97），
  但真实单目检测器对 extent 估计错误，导致 object size 几乎无增益。
  把相机内参作为文本塞进 prompt 反而把 MRA 降到 0.17。度量几何应封装成可调用工具，而非语言化进上下文。
- 误差分解协议：同一工具链下比较 real detector / GT oracle / VLM-free 几何天花板，
  分离 perception error 与 orchestration(error)。结论：三项任务瓶颈在检测器，relative direction 瓶颈在模型。

## 方法
- 数据：ReVSI-Bench ARKitScenes 子集，每题 16 帧候选；合并原始 ARKitScenes 内参/外参与 GT 3D boxes。
- 帧选择：用 GT 3D box 角点投影到各候选帧，保留角点最靠内的帧（load-bearing，依赖 GT box）。
- 工具循环：VLM 以 CoT 逐次调用 `<tool_call>` JSON，坐标/矩阵留在 host 缓存，模型不做算术。
- 工具链：detect_object_3d → project_box_to_world（用相机 pose 提到共享世界系）→
  calculate_object_distance / size / bearing。
- 距离几何：GT 框上 center-to-center MAE 0.644 m vs surface-to-surface 0.077 m；
  benchmark GT 是 surface-to-surface，故必须做 OBB surface distance。
- 检测器后端可换：GT oracle / Cube R-CNN / OVMono3D / WildDet3D / GroundingDINO+DepthPro。

## 指标
- 数值题 MRA = (1/|C|) Σ_{θ∈C} 1[ |x̂−x|/x < 1−θ ]，C={0.5,0.55,…,0.95}。
- 分类题 exact-letter accuracy。

## 对 ABCD 四线的具体启示
- **A**：object size 的瓶颈是检测器 extent，不是优化器——解释了本项目"深度/联合优化反而恶化尺寸"。
  应设计"GT box vs 预测 box"消融分离感知误差与几何求解误差，与本文误差分解对齐。
- **B**：把置信度/可观测性做成工具可调用的几何量，而非 prompt 文本；重做可观测性→误差相关性研究。
- **C**：工具调用序列本身可视为一种"闭环修复"动作空间，与 C-reassoc 的离散枚举对照。
- **D**：像素→世界系的 lift 依赖相机 pose/intrinsics；房源图无 pose，只能用定性/弱监督，不可虚构。

## 复现等级
- 本文：L0（精读原文，未运行官方代码）。官方代码入口未确认。
- 需要数据：ReVSI `3dlg-hcvc/ReVSI`（已加入下载队列）。
- 需要权重：Qwen3.5-4B（第一优先级，未下载）。WildDet3D / Cube R-CNN / DepthPro（未获取）。
