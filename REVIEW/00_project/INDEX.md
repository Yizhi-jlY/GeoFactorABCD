# 总体研究计划与核验

状态：READY_FOR_REVIEW（Agent 自行检查；不需要用户逐项批准）；研究方案与 CPU P0 已交付，正式实验未执行。

## 证据
- [docs/00_研究计划.md](../../docs/00_研究计划.md)
- [docs/04_文献与Baseline.md](../../docs/04_文献与Baseline.md)
- [docs/05_数据与协议.md](../../docs/05_数据与协议.md)
- [docs/06_代码框架与接口.md](../../docs/06_代码框架与接口.md)
- [docs/07_实验矩阵.md](../../docs/07_实验矩阵.md)
- [docs/08_论文与交接.md](../../docs/08_论文与交接.md)
- [REVIEW/00_project/data_audit.json](../../REVIEW/00_project/data_audit.json)
- [REVIEW/00_project/tests.log](../../REVIEW/00_project/tests.log)
- [REVIEW/00_project/P0报告.md](../../REVIEW/00_project/P0报告.md)
- [results/P0_synthetic/run.json](../../results/P0_synthetic/run.json)
- [results/P0_verified/run.json](../../results/P0_verified/run.json)
- [configs/matrix.csv](../../configs/matrix.csv)
- [docs/AI_HANDOFF.md](../../docs/AI_HANDOFF.md)

## 未完成/限制
- 公开数据 GT 待准备，正式复现/训练尚未执行
- 部分原文完整表图未取得，已标 NOT_REPORTED

## 补充检查
- [原文复现任务书](../../docs/09_原文复现任务书.md)
- [P0 合成结果图](P0_visual.png)
- [本地看板 HTTP 测试](dashboard_check.log)
- [P1 拟冻结设置](../../configs/p1_proposed.json)

## ABCD 增量交付（2026-11-30）
- [统一四线实施与真实 P0](../../docs/13_ABCD_统一四线实施与验收.md)
- [D 任务索引](../D_sketch/INDEX.md)
- [17 tests 日志](tests_abcd.log)
- [ABC 回归 run](../../results/P0_ABCD_regression/run.json)
- [D rendered P0](../../results/P0_ABCD_rendered/run.json)
- [D 数据集契约](../../results/P0_D_dataset/manifest.json)
- [ABCD dashboard HTTP自查](dashboard_abcd_check.log)
- [交付审计](交付审计.md)

历史 ABC 的九个测试和旧运行保留；新四线代码检查见本节。GPU、外部模型、真实尺寸 GT 未运行。
