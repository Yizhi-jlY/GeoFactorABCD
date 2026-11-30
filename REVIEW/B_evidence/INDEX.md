# B｜观测信息和 Qwen

状态：READY_FOR_REVIEW（Agent 自行检查；不需要用户逐项批准）；研究方案与 CPU P0 已交付，正式实验未执行。

## 证据
- [docs/02_B_可观测性.md](../../docs/02_B_可观测性.md)
- [geofactor/evidence.py](../../geofactor/evidence.py)
- [geofactor/providers/qwen.py](../../geofactor/providers/qwen.py)
- [scripts/train_qwen_sft.py](../../scripts/train_qwen_sft.py)
- [geofactor/reward.py](../../geofactor/reward.py)
- [results/P0_synthetic/run.json](../../results/P0_synthetic/run.json)

## 未完成/限制
- lf2 的四场景 Qwen 零样本推理已归档，完整标签通过 3/4。 [P1 GPU 实测](../P1_abcd/INDEX.md)
- Qwen 训练仍待执行
- 候选校准、GRPO及公开评测未完成
