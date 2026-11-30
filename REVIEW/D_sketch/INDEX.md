# D｜原图几何标注与跨视角一致性
状态：READY_FOR_REVIEW（Agent 自查；无需用户逐项批准）

- [D 模型、公式、语义契约](../../docs/10_D_几何标注生成.md)
- [D 直接文献/原文复现卡](../../docs/11_D_文献与Baseline.md)
- [D 训练与代码任务书](../../docs/12_D_训练与实验任务书.md)
- [四线总实验与实际 P0](../../docs/13_ABCD_统一四线实施与验收.md)
- [参数配置](../../configs/p0_abcd.json)
- [D P0 run](../../results/P0_ABCD_rendered/run.json)
- [v0 程序原图](../../results/P0_ABCD_rendered/scene/v0.png) | [透明层](../../results/P0_ABCD_rendered/oracle_renderer/v0_layer.png) | [原图叠加](../../results/P0_ABCD_rendered/oracle_renderer/v0_overlay.png) | [SVG](../../results/P0_ABCD_rendered/oracle_renderer/v0.svg)
- [v1 噪声标注](../../results/P0_ABCD_rendered/noisy/v1_overlay.png)
- [数据生成真值与场景分割](../../results/P0_D_dataset/manifest.json)
- [训练 JSONL](../../results/P0_D_dataset/train.jsonl)（程序目标）
- [标注评估脚本实际输出](../../results/P0_ABCD_rendered/noisy_eval.json)
- [测试日志](../00_project/tests_abcd.log)
- [完整四线检查](../00_project/INDEX.md)

lf2 已完成真实 Qwen 零样本推理。八个候选视角中有七个通过格式校验，零个点因子通过像素验证。 [P1 GPU 实测](../P1_abcd/INDEX.md)

LoRA、原生 RGBA 生成、正式公开 benchmark、raster association、相机与户型自动解析、flow LoRA 和 GRPO 仍待执行。
