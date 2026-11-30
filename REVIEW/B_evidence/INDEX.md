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
- Qwen真实推理与训练未执行
- 候选校准、GRPO及公开评测未完成