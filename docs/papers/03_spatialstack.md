# 论文精读 03：SpatialStack（arXiv:2603.27437v1）

> 精读日期 2026-11-30。来源：arXiv HTML 全文（arxiv.org/html/2603.27437v1）。
> 与本项目关系：**VGGT 分层几何融合**——直接关联第一优先级模型 VGGT；
> 其"浅层几何→细粒度感知、深层几何→高级推理"的分层结论对 A/B 线可辨识性研究有启发。

## 元数据
- 标题：SpatialStack: Layered Geometry-Language Fusion for 3D VLM Spatial Reasoning
- 作者：Jiang Zhang, Shijie Zhou, Bangya Liu, Achuta Kadambi, Zhiwen Fan（TAMU/UCLA/Google/UW-Madison）
- 时间：2026-03-28，arXiv:2603.27437v1 [cs.CV]，CVPR 2026
- **项目主页：https://spatial-stack.github.io/**（代码入口待从主页核实）

## 核心方法
- 问题：已有多视图几何 + VLM 方法只融合几何编码器**最后一层**特征，丢弃 DPT 架构中间层的层次几何信号。
- 方案：SpatialStack 分层融合——把 VGGT 多层几何特征经 layer-specific projector 逐级注入 LLM decoder 的连续层。
- 层次规律：浅层几何特征增强细粒度空间感知（low-level，如比较点/深度），深层特征支持高级上下文推理（high-level，如跨视图距离）。
- 实现 VLM-SpatialStack：基于 Qwen 系列（Qwen2.5 → 4B，Qwen3.5 → 5B）。

## VGGT 层选择
- 原文默认索引 {4, 11, 17, 23}；去掉 layer 4（初步测试表现差，网络深度不足）。
- 几何编码器 24 层，视觉编码器 32 层；按比例对齐（50%/75%/100% 深度）做特征相似性可视化。

## 训练
- 数据：SPAR 子集、LLaVA-Hound 子集、VLM-3R 的 ScanNet split、VSI-590K 部分。
- 设置：batch size 64，lr 1e-5，AdamW，warmup 0.03，cosine schedule。
- 冻结：geometry encoder（VGGT）和 vision encoder；可训练：geometry token merger + LLM decoder。
- 损失：标准语言建模交叉熵。

## 核心结果（原文表格数值）
- CV-Bench（2D/3D/Avg %）：
  - Qwen2.5-VL-3B 67.9 / 70.4 / 69.2
  - Qwen3.5-4B 79.7 / 90.2 / 85.0
  - SpatialStack-4B (Qwen2.5) 75.4 / 87.0 / 81.2
  - **SpatialStack-5B (Qwen3.5) 78.9 / 92.2 / 85.5**（开源 SOTA）
  - GPT-4o 74.8 / 83.0 / 78.9
- VSI-Bench：SpatialStack-5B 在多数列为开源最佳，无路径规划训练数据仍零样本超过所有开源系统。
- 通用能力：MMBench 83.42、Video-MME 63.74、BLINK 55.46、TempCompass 69.37（无灾难性遗忘）。
- 补充材料 Tab C（CV-Bench zero-shot）：SpatialRGPT 72.7、Spatialbot 68.0、Ours 86.5。

## 复现等级
- 本文：L0（精读原文，未运行代码）。代码入口需从项目主页核实。
- 依赖模型：VGGT（第一优先级）、Qwen3.5-4B/5B（第一优先级）。

## 对 ABCD 的启示
- 分层融合说明"可辨识性"本身随层级变化——B 线应研究不同几何层特征对尺寸轴误差的预测力，
  而非单一 identifiable 标志。
- VGGT 作为几何编码器输出 depth/pose/point map，可作为 A 线"预训练三维重建模型"对照与 D 线几何一致性约束。
