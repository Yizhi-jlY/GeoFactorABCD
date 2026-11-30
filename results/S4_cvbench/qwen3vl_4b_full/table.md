# CV-Bench 全量评测 — Qwen3-VL-4B-Instruct（Level-V）

- 契约: cvbench-1.0 / level=V
- 样本: 2638 题全量（per_task=9999, seed=42），解析成功 2555/2638
- 耗时: 2749.5s（lf2 RTX4090, BF16, max_pixels=307200, greedy）
- **总体 accuracy = 0.8241**，随机基线 = 0.4180

| 任务 | n | accuracy |
|---|---:|---:|
| 2D/Count | 788 | 0.6891 |
| 2D/Relation | 650 | 0.8292 |
| 3D/Depth | 600 | 0.9417 |
| 3D/Distance | 600 | 0.8783 |

## 分层说明
- Level-V（VQA accuracy），**不得与 Level-M 的 MAPE（米）混排或同榜**。
- CV-Bench 无米制绝对尺寸/相机位姿/深度/实例掩膜（target_size 是像素面积）；不提供 Level-M 真值。
- 这是本项目统一契约下的零样本 baseline，**不构成任何外部论文的复现**。
- 未解析 83/2638 计为错误（contract: 未解析一律计错）。
