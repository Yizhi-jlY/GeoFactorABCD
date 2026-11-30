# A｜几何逆问题

状态：READY_FOR_REVIEW（Agent 自行检查；不需要用户逐项批准）；研究方案与 CPU P0 已交付，正式实验未执行。

## 证据
- [docs/01_A_几何重建.md](../../docs/01_A_几何重建.md)
- [geofactor/geometry.py](../../geofactor/geometry.py)
- [geofactor/problem.py](../../geofactor/problem.py)
- [geofactor/solve.py](../../geofactor/solve.py)
- [geofactor/assemble.py](../../geofactor/assemble.py)
- [results/P0_synthetic/run.json](../../results/P0_synthetic/run.json)

## 未完成/限制
- 真实相机/户型/实例自动初始化未完成
- 权重未运行；合成非准确率证明

## 第三轮 · A 线（共享模块同源，权威数值在 ABC 仓）

- cover 单向轮廓残差（消除掩膜内缩偏置）：全量 n=8 A 18.83→14.92%、
  B 19.09→14.70%、C 20.93→15.28%，仍劣于 category_prior 12.23%（负结果）。
- 多起点初始化（固定 5 起点、按 train loss 选、不碰 GT）：单起点 14.895%
  → 多起点 15.193%，`base` 0/8 被选中 → **负结果**；train loss 最小盆地 ≠ 最小 MAPE。
- 证据：ABC `_bench_cover/table.md`、`results/P1_multistart/multistart.json`、
  `REVIEW/A_geometry/INDEX.md`。额外预算 5 次 fit/景已如实登记。