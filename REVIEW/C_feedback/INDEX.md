# C｜离散连续几何反馈

状态：READY_FOR_REVIEW（Agent 自行检查；不需要用户逐项批准）；研究方案与 CPU P0 已交付，正式实验未执行。

## 证据
- [docs/03_C_闭环校正.md](../../docs/03_C_闭环校正.md)
- [geofactor/feedback.py](../../geofactor/feedback.py)
- [geofactor/overlay.py](../../geofactor/overlay.py)
- [geofactor/providers/qwen.py](../../geofactor/providers/qwen.py)
- [results/P0_synthetic/run.json](../../results/P0_synthetic/run.json)

## 未完成/限制
- 仅合成确定性反馈；独立 test loss 未改善
- Qwen多模态反馈待真实图/权重测试

## 第三轮接续（2026-11-30，共享模块同源）

C 线权威结论与全部数值表在 **ABC 仓 `REVIEW/C_feedback/INDEX.md`**（本仓
`geofactor/feedback.py` 经 `scripts/sync_shared.py` 与其逐字节一致）。要点：

- 新增原子整视图实例重关联 `C-reassoc`（`reassociation_actions` / `repair_reassoc`），
  由独立 guard 损失门控，取消 log-size 信赖域；`tests/test_reassoc.py` 3 项通过。
- 注入 1 处交换错误（n=8，cover 配置）：C 60.14% → **C-reassoc 50.28%**（改善 9.86 pp，
  A 82.05%）；无错误 val 上接受率 **0.0**、与 B 完全一致（无误修）。
- **部分修复、不显著**：bootstrap CI 30.28%–72.80%；3 景改善、1 景恶化 −66.21 pp、
  2 景漏修、1 景选错视图。**H3 未获支持**，不得写成 C 线有效。
- 等预算证据：`C-reassoc` 11.88 次动作/景 vs 原 `C` 12.67 次/景，同 cfg 上限。