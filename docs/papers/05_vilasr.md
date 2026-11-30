# 论文精读 05：ViLaSR（arXiv:2506.09965）

> 精读日期 2026-11-30。来源：arXiv PDF（arxiv.org/pdf/2506.09965）。
> 与本项目关系：**C 线/D 线相关**——"画图推理"（drawing to reason in space），
> 是一种可学习的视觉闭环，可对照本项目 C 线的离散修复循环。

## 元数据
- 标题：Reinforcing Spatial Reasoning in Vision-Language Models with Interwoven Thinking and Visual Drawing
- 作者：Junfei Wu, Jian Guan, Kaituo Feng, Qiang Liu, Shu Wu, Liang Wang, Wei Wu, Tieniu Tan（CASIA/Ant/CUHK）
- 时间：2025-06（ NeurIPS 2025 poster）
- **官方代码：https://github.com/AntResearchNLP/ViLaSR**
- **官方模型：https://huggingface.co/AntResearchNLP/ViLaSR**

## 核心范式
"drawing to reason in space"：让 LVLM 通过基本绘图操作（标注 bbox、画辅助线）在视觉空间推理，
避免文本空间丢失空间细节，也避开专用感知工具的性能天花板（与 R3D/Seeing-Is-Not-Measuring 的 tool 路线相对）。

## 三阶段训练
1. 合成数据冷启动：建立基本绘图能力；
2. 反思式拒绝采样（reflective rejection sampling）：强化自我修正；
3. 强化学习：直接优化目标奖励。

## 核心结果（原文表 1）
- ViLASR 相对 Qwen2.5-VL-7B w/o reasoning 平均提升 **18.4%**。
- 各基准：MAZE 98.2（+64.5 vs SpaceR 38.6/VisCoT 26.0）、SpatialEval 63.9（+5.4）、
  VSI-Bench 45.4（+12.7）、Video 37.6（+5.9）、Multi-view 30.2（+3.3）。
- 超过 LLaVA-OneVision-72B 等更大开源模型。
- 消融：反思拒绝采样强化自修正，RL 释放推理潜力，三阶段均关键。

## 与 SketchVLM 的对照
- SketchVLM（arXiv:2604.22875，主页 sketchvlm.github.io）：training-free、模型无关，
  生成非破坏性可编辑 SVG overlay，注释-文本对齐 95.5%，七任务准确率最高 +28.5 pp，
  注释质量 1.48x；微调草图模型 ViLaSR/ThinkMorph 泛化较差。
- 二者构成"训练式 vs 免训练式"视觉标注推理的两条对照路线，对应 D 线"原生图像标注生成"分支。

## 对 ABCD 的启示
- **C 线**：ViLaSR 的绘图-反思-修正循环是 C-reassoc 离散修复的"生成式"对照；
  可设计"Qwen 画辅助线/标注 → 几何求解 → guard 验证"分支，与确定性枚举等预算比较。
- **D 线**：绘图操作=像素级标注，是"原生图像标注生成"的直接方法；但需验证标注是否对齐原图像素
  （SketchVLM 强调非破坏性 overlay 与对齐指标）。
- 注意：ViLaSR/SketchVLM 是定性/空间关系任务，非 Level-M 米制尺寸，不得混入 MAPE 主表。

## 复现等级
- L0（精读摘要+表格+PDF 方法段，未运行）。代码/模型入口已确认，未下载。
