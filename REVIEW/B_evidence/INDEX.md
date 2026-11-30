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
- 候选校准、GRPO及公开评测未完成 → **更正：split-conformal 校准本轮已完成（负结果）**；GRPO / 公开评测仍未完成

## 第三轮 · B 线校准（共享模块同源）

权威数值表在 **ABC 仓 `REVIEW/B_evidence/INDEX.md`** 与
ABC `results/P1_calibration/calibration.json`。要点：val 6 校准 / test 8 独立评估，
目标 90% 覆盖实测 94.55–98.21%（过度保守）；弃权率 22.22–23.61%，
但可辨识轴 MAPE 14.67% ≈ 弃权轴 14.78% → **弃权无 selective-risk 收益**。
C 的 L 轴分位数 136.6% > 1（区间下界为负）。样本 6/8 景、合成域，H2 未获支持，
不得外推。B 的 Qwen 零样本与 D 线结果见 `REVIEW/P1_abcd/INDEX.md`。
