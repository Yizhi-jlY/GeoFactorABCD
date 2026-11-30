# D 文献调研、原文复现与统一比较任务书
检索核查时点：2026-11-30。下列为原始论文/官方仓库/模型卡；研究主张是待验假设。原文在不同 benchmark 上报告的数值不能直接当作室内尺寸结果。所有外部权重尚未运行，版本/commit/环境必须在获权并下载后锁定。A/B/C 完整来源卡见 04、09。

## 1. 直接前沿与优先级
|优先级|方法（年份/出处）|原文任务与机制|本项目对照及边界|
|---|---|---|---|
|P1|[Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B), [Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct)|原生多模态理解、空间定位；不是 RGBA 生成器|D0/1 零样本 JSON、LoRA SFT 同模型强对照，坐标单位实测|
|P1|[SketchVLM](https://aclanthology.org/2026.emnlp-main.2449/)（EMNLP 2026）, [官方代码](https://github.com/Brandon-Collins7/sketchvlm), [项目](https://sketchvlm.github.io/)|网格坐标→结构化 XML/SVG 原图叠加，可迭代绘制；原文报告诸视觉推理任务改善，非 metric 尺寸|最直接向量 baseline，先忠实复现，再用同 Qwen 骨干实现其 grid+stroke 提示方法；两者分表|
|P1|[ViLaSR](https://arxiv.org/abs/2506.09965)（NeurIPS 2025）, [官方代码](https://github.com/AntResearchNLP/ViLaSR)|Qwen2.5-VL-7B，cold start、reflective rejection sampling、RL，视觉工具辅助空间推理；原文报告平均 18.4% 改善，注意其任务定义|忠实 checkpoint 对照、绘制工具与反思；无原生尺寸接口时仅比较其空间任务或有明确 adapter 的统一任务|
|P1|[Qwen-Image-2.1](https://github.com/QwenLM/Qwen-Image-2.1), [权重](https://huggingface.co/Qwen/Qwen-Image-2.1), [Turbo](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo)（2026-09/10）|条件图像生成，原生 RGBA capability；40-step 常规、8-step Turbo；官方视觉生成组件 7B（另有条件编码器等，不是总计仅7B）|D-raster 真正生成透明标注层；原生输出可能错位/尺寸不匹配，不能承诺严格对齐|
|P1|[Qwen-Image-Edit-2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511)|编辑整图保持内容，非确定性无损|整图画线对照；统计原照片漂移；无 native RGBA 不伪造|
|P1|[SAM 3](https://github.com/facebookresearch/sam3) + LSD/Hough + plane/cuboid|实例分割与经典线检测|无需生成训练的强几何 baseline；同 roster/像素/预算，先校准，再计算点线|
|P2|[Thinking with Visual Grounding](https://arxiv.org/abs/2606.16122), [代码](https://github.com/Jun-Kai-Zhang/visually_grounded_thinking), [TVG](https://huggingface.co/datasets/JunkaiZ/TVG)（2026 预印本）|Gemma3-4B-IT，SAM3 mask 导出的 point/box 标注及 grounding reward|训练机制参考，复现 TVG 原任务；同 Qwen 主干重做 reward 是改写，不是原方法|
|P2|[Visual Reasoning Through Tool-Supervised Reinforcement Learning](https://openaccess.thecvf.com/content/CVPR2026F/html/Dong_Visual_Reasoning_Through_Tool-Supervised_Reinforcement_Learning_CVPRF_2026_paper.html)（CVPR Findings 2026）|工具监督的课程学习，画点/线、crop/rotate、答案 reward|工具动作训练与 C/D 联动参考；其图表线定位不等同室内边|
|P2|[Pointing at Parts](https://openaccess.thecvf.com/content/CVPR2026/html/Tsai_Pointing_at_Parts_Training-Free_Few-Shot_Grounding_in_Multimodal_LLMs_CVPR_2026_paper.html), [代码](https://github.com/seantsai1105/Pointing-at-Parts)（CVPR 2026）|DINOv3 支持图+MLLM attention，training-free few-shot part grounding|同 support examples 条件做局部角点 grounding 比较；不能把 part grounding 原成绩作尺寸结果|
|P2|[Visual Sketchpad](https://arxiv.org/abs/2406.09403), [项目](https://visualsketchpad.github.io/)（2024）|视觉工具绘图，辅助 GPT-4o 等推理|自反思/工具 baseline；用本地 Qwen 重写是 style baseline|
|P2|[Latent Sketchpad](https://arxiv.org/abs/2510.24514), [项目](https://latent-sketchpad.github.io/)（2025）|连续 visual latents + decoder，Qwen2.5-VL；MazePlanning 等|研究 latent visual thought；不能默认输出原像素对齐几何图层|
|P2|[HATCH](https://proceedings.mlr.press/v306/oi26a.html)（ICML 2026）|局部视觉 patch 对齐及 viewpoint action|多视角 token grounding/选择证据机制参考，非 direct metric size baseline|
|P2|[G²VLM](https://openaccess.thecvf.com/content/CVPR2026/html/Hu_G2VLM_Geometry_Grounded_Vision_Language_Model_with_Unified_3D_Reconstruction_CVPR_2026_paper.html)（CVPR 2026）|统一重建与 geometry-grounded VLM|A/B/D 的强近邻，核心差异要由相同输入/尺寸任务验证|
|P2|[LocateAnything3D](https://openaccess.thecvf.com/content/CVPR2026/html/Man_LocateAnything3D_Vision-Language_3D_Detection_with_Chain-of-Sight_CVPR_2026_paper.html)（CVPR 2026）|二维 grounding→三维 detection、Chain-of-Sight|同任务可取 OBB 长宽高，坐标系/姿态/尺度一并核对|
|P3|[MIRA](https://openaccess.thecvf.com/content/CVPR2026/html/Zhou_When_Visualizing_is_the_First_Step_to_Reasoning_MIRA_a_CVPR_2026_paper.html), [ReImaGin](https://arxiv.org/abs/2609.16409)（2026）|先可视化/图像生成再推理，包含空间等任务|独立 reasoning 辅助方向，不等于观测可靠性|
|P3|[Visual generation may hurt reasoning, 2026-11-25 预印本](https://arxiv.org/abs/2611.34935)|比较生成增强与基线，13 对平均降低 3.7 pp、10 个任务中 9 个下降（原文设置）|必须设置不生成、匹配 compute、注入错图层和随机层控制，防止假提升|
|P3|[PaintBench](https://github.com/PaintBench/PaintBench), [GRADE](https://github.com/VisionXLab/GRADE)|图像编辑/生成评估|用于 preservation 指标设计，不代替定位/尺寸评估|
|探索|[Qwen Image 3.0 产品说明](https://qwen.ai/blog?id=qwen-image-3.0)|实际图片形态标注等产品示例|只作定性启发；未确认公开本地权重、不得作为可复现开放权重基线|

上述数值只引用原论文各自任务，不做跨任务汇总。应优先读原文方法、补充材料、官方脚本 checkpoint 数据预处理章节，实际跑原文表格；不可只做 prompt demo 就自称复现。

## 2. 原文复现卡（强制 faithful vs common）
### SketchVLM —— 最强直接对照
- 原文卡：EMNLP 2026 页面和 README，核对原任务 7 benchmark、数据、网格生成参数、坐标原点、评价；原摘要报告最高约 28.5 pp 改善、标注质量 1.48×（不是本任务目标）。
- 官方脚本 README 例：`python collab_sketch_with_label.py --llm PROVIDER --model MODEL --mixed-dir DATA --adaptive-grid --target-cols 50 --target-rows 50 --min-cell-px 20`；逐步模式 `--mixed-stepwise --mixed-max-turns 40`；`python render_strokes_postprocess.py --results-dir RUN --base orig --origin bottom-left`。先确认对应 commit 的 CLI，permission/数据 license；不向外部 API 发送房源。
- 复现输出：官方原始任务指标、trace、画笔动作、SVG；统一对照 D：同一张照片叠加网格、同一 roster与Qwen、颜色/线宽、原点转换，输出统一 annotation contract，失败依原文和共同政策各算一次。对照 D-Full（增加训练/几何）必须还与 D-SFT（相同训练规模）比较，不能把训练增益归因几何。

### ViLaSR
- 原始权重/训练入口见官方仓库。用 `eval/infer.sh CKPT MODE`（README 对 zero_shot/cold_start/reflective/rl 的说明），后 `sh eval/evaluate.sh`；具体数据与 checkpoint 路径按 pinned README 填写。先从 checkpoint inference，而非重训，作者 RL 给出的 8 或 32 张 80GB 配置是参考，非本地预算。
- 忠实复现空间 QA 原表、评估工具调用与推理耗时。统一 benchmark 转换成实际几何 point/line task，保留原接口不能直接兼容的项目为 N/A；记录 adapter。训练数据不可包含我们的测试场景，重叠未知必须注明。
 
### Qwen-Image-2.1 与 Turbo
- 官方 repo/model card：`QwenImage21Pipeline.from_pretrained(...,torch_dtype=torch.bfloat16).to("cuda")` → `pipe(prompt=...,image=raw,num_inference_steps=40,generator=...).images[0]`；Turbo 8 steps。官方文档要求与其 checkpoint 相匹配的 diffusers/transformers 版本（README 指定条件核验后锁定，勿混用 Qwen-VLM 环境）。
- 原始任务：发布页 demo 重跑（没有独立可复现室内标注尺寸表，标记 NOT_REPORTED）。native mode、resolution、seed、memory、用户指令均保存。RGBA 官方提示明确 transparent 与 alpha，直接保存 native，不后处理成伪透明。
- 统一 benchmark：D-native 和 D-full-edit、vector layer 同约定语义、线粗与颜色；如果 native canvas 不同，官方映射未核实之前为失败/未知不是自动缩放成功。RGBA 颜色分割→PCA 提议仅作 geometric line task；后续语义 association 同一模型/预算另报告。Qwen Research License 等以模型卡为准，本地科研不等于许可商用。
- `scripts/qwen_image_sketch.py` 实现推理流程但未加载 checkpoint；先实际 import pipeline/版本、做公开单样本 smoke、确认 RGBA 与 size，才开始正式运行。

### TVG、POP、工具监督 RL
先在官方 TVG grounding/POP PACO/InstructPart/PartImageNet++ 可用子集和官方指令工具 benchmark 重跑报告，记录原指标、原训练规模、原 checkpoint。共同任务的转化只允许用固定语义点标签、同样 support data；未提供代码/权重的过程列待取得。训练时对比 Qwen-SFT、Qwen-SFT+grounding reward、Qwen-SFT+geometry reward，避免把 backbone 差异归因约束。

## 3. 需要直接运行的对照组
D01 SAM/LSD geometry-only、D02 Qwen-direct annotation、D03 同 Qwen grid SVG、D04 官方 SketchVLM、D05 ViLaSR checkpoint、D06 Qwen SFT、D07 D-head no geometry、D08 D-head geometry、D09 D-raster native、D10 Turbo、D11 full edit、D12 D-hybrid raw verifier、D13 D-hybrid + B/C、D14 renderer oracle（仅上限）。既报告纯标注也报告接相同 solver 后 metric。若预算有限：D01/02/03/06/07/08/09/10/11 是最低合理集合；03 风格实现不能顶替 04 原文复现。
