# P1 · ABCD 四线合成实验（2026-11-30）

## lf2 · Qwen3-VL 零样本 GPU 实测

在 lf2 的 3 号 RTX 4090 上使用 BF16 运行 Qwen3-VL-4B-Instruct，固定 Hugging Face revision 为 `ebb281ec70b05090aa6165b016eac8ec08e71b17`。权重经 ModelScope 下载后通过该 revision 的 SHA-256 校验。合成集采用服务器的 6/4/4 划分，实测为 seed 1200–1203 四场景，每景三件家具、两个候选视角。B 和 D 只读取候选视角。 [模型校验](../../results/P1_qwen_lf2/env/checkpoint.json) · [复跑命令](../../deploy/README.md)

| 检查 | 实测 |
|---|---|
| 共享 GPU smoke（在 ABC 源码运行） | 单图 1.66 秒，B 标签 9.69 秒，10/10 个标签通过校验 |
| smoke 峰值显存 | 分配 8.56 GiB，保留 8.68 GiB |
| B 标签 | 4/4 次生成可解析为 JSON，3/4 场景通过完整契约 |
| B 尺寸 MAPE | 三个可配对场景 20.997% → 19.992% |
| D 标注 | 9/9 次生成可解析为 JSON，7/8 个视角通过格式与坐标校验 |
| D 原图点 PCK@5 px | 召回 0/15，精确率 0/4，0 个候选因子通过像素验证 |
| D→A 尺寸 MAPE | 轮廓 A 19.433%，去轮廓 A 16.013%，D→A 16.013%（各 4 场景） |

**B 线。** seed 1203 只返回 4/10 个标签。其余三景排除了 24/28 个候选因子，其中两景只剩必选因子。B 的逐场景结果与 ABC 实跑一致。 [B 逐场景输出](../../results/P1_qwen_lf2/b/summary.json) · [B 原始响应](../../results/P1_qwen_lf2/b/qwen_calls.jsonl)

**D 线。** seed 1200 的 v0 两次返回超出原图边界的可见点，视角被拒收。通过校验的七个视角中，六个返回空标注，另一个返回四点，均未通过像素验证。D→A 与去轮廓 A 保留相同的深度点和先验，两个输出在四景逐一相同。默认预算下这两组在 seed 1202、1203 未收敛，表中记录的是停止时的值。 [D 汇总](../../results/P1_qwen_lf2/d/report.json) · [逐视角与求解状态](../../results/P1_qwen_lf2/d/summary.json) · [D 原始响应](../../results/P1_qwen_lf2/d/qwen_calls.jsonl)

使用缓存预测将求解上限从 160 次提高到 640 次，seed 1202 收敛，seed 1203 仍未收敛。两组在复查中仍逐场景一致。 [求解复查](../../results/P1_qwen_lf2/d/solver-audit.json)

本地和 lf2 各通过 37 项 CPU 单测。P0 尺寸 MAPE、测试损失和秩与原记录逐项一致，D 的线段端点 MAE 有小于 `1e-15 px` 的浮点差异。 [CPU 回归](../../results/P1_qwen_lf2/env/cpu-audit.json) · [Smoke 报告](../../results/P1_qwen_lf2/smoke/report.json)

## 结论先行（negative / neutral pilot）

在本轮受控合成数据上，**几何联合优化（A）没有超过"深度初值"与"类别中位数先验"两个简单基线**：
A=18.8%，depth_box=15.4%，category_prior=12.2%（MAPE，n=8 场景，bootstrap CI 见 summary.json）。
B 的信息选择在同预算下与随机/置信排序无显著差异（18.8–19.1%），C 的关联修复在本轮未带来改善（20.9%）。

因此 H1/H2/H3 **在本数据上未被支持**。这不是"方法失败"的最终结论，而是说明：
1. 当前自建合成集里，**深度轴（width，即远离相机的一轴）** 误差最大（20–27%），且单侧深度观测下确实不可辨识，
   而初始化已经把 L/H 估得较准，几何重估主要在这一轴上"漂移"；
2. 类别先验在此合成分布下偏强（lognormal σ=0.13），需要真实公开数据（ARKitScenes/3D-FRONT）才能给出有意义的比较；
3. 本轮真正交付的是**可复现的端到端管线与错误分析**，而不是论文成绩。

## 协议（可复现）

| 项 | 设置 |
|---|---|
| 数据 | 程序化生成室内场景，2 个家具/场景，4 个相机（2 candidate + 1 guard + 1 test 的视角划分） |
| 输入 | RGB + 实例掩膜（腐蚀 1px）+ 带噪深度（σ=0.6%、1% 空洞）+ 噪声位姿（0.04 m / 0.015 rad）+ 平面图（比例先验 100 px/m，真值 95 px/m） |
| 尺度 | 平面前景尺寸来自 0.90 m 门洞标准（本版改为显式先验，见下）；`plan_scale` 因子 σ=0.06 |
| 划分 | train 10 / val 6 / test 8，GT 仅用于评测，不进入推理 |
| 指标 | 每轴相对误差（length/width/height）、MAPE、within-10%、可辨识轴 MAPE、弃权率、bootstrap 95% CI |
| 复现 | `python scripts/build_dataset.py --out data/dataset` → `python scripts/run_benchmark.py --dataset data/dataset --out results/P1_abcd` |

管线（全部可从代码追溯）：
`world.generate → render.render → perception.observe（掩膜腐蚀/漏检/合并）→ associate.match_views（跨视图跟踪，可注入交换错误）
→ plan.render_plan/parse_plan（墙线 + 家具矩形 + 尺度先验）→ compile_factors（轮廓/深度点/平面/地面/相机先验）
→ solve.fit（Huber, 置信度一次加权）→ evidence.select（Schur 信息贪心）→ feedback.repair（guard 门控 + 信赖域）`

## 事实表

见 [table.md](../../results/P1_abcd/table.md)。要点：

| method | MAPE all | length | width | height | within10 |
|---|---:|---:|---:|---:|---:|
| depth_box（仅深度初值，不解算） | 15.37 | 14.23 | 20.42 | 11.45 | 47.22 |
| category_prior（train 中位数） | 12.23 | 12.51 | 11.03 | 13.16 | 47.22 |
| A（联合鲁棒拟合） | 18.83 | 14.34 | 26.52 | 15.63 | 45.83 |
| B（信息选择） | 19.09 | 17.13 | 25.52 | 14.63 | 40.28 |
| C（闭环修复） | 20.93 | 24.13 | 25.85 | 12.81 | 45.83 |

## 已定位的具体问题

1. **深度轴不可辨识**：单侧深度仅覆盖可见面，`width` 无约束，优化器收敛到边界值（0.05 m 下界）。
   证据：width 误差 20–27%，且 A 在该轴比初值更差。→ 需要真实双侧观测、或显式弃权（`calibrate.py` 已实现）。
2. **初始化偏差被优化放大**：`refine_cuboid` 的轮廓 IoU 搜索对 L/H 有效，对 W 无效；连续优化在
   轮廓 + 点云 + 平面三类残差间没有足够信息区分"盒子变小"与"相机后移"。
3. **C 无可修目标**：本轮 test split 未注入关联错误（`--swap-errors 0`），C 只能改平面角点配对，属噪声改动。
   → 需在 test 中注入 1–2 个跨视图交换错误后重跑。
4. **plan 比例尺**：像素法（门洞/墙带）在本合成图上不稳定（噪声使缺口检测失败），已改为
   "显式先验 + σ=6%"，并新增 [Qwen 平面图读数](../../geofactor/providers/plan_reader.py) 作为真实来源。

## 下一步（按优先级）

1. 在 test split 注入 `--swap-errors 1..2`，验证 C 的 guard 接受率与尾部误差（H3 的可证伪形式）。
2. 用 Qwen-VL 读平面图尺寸（`providers/plan_reader.py`）替换比例先验，记录读数误差。
3. 公开真值数据（ARKitScenes 3DOD 标注 + 视频帧）替换合成集；`data/arkitscenes.py` 已给出契约解析。
4. 对 `width` 轴输出弃权而非点估计，报告 selective risk / coverage。

## 复现边界

- 所有数值来自本机 CPU 运行（`python 3.13`，numpy 2.5.5 / scipy 1.18.1），随机种子固定。
- 每场景 2 个物体、4 视图，样本量小（n=8），CI 宽，不能外推到真实房源。
- 合成图像与真实照片存在域差异；本报告不主张 SOTA，也不把合成结果当作论文成绩。

## D 线专项（本轮）

| 项 | 结果 |
|---|---|
| D→A/B/C 合成链路复跑 | 与 `docs/13` 表一致：oracle 0.613%、noisy 0.977%、corrupt 2.540%、verified_corrupt+B 2.540%、verified_corrupt+C 1.559% |
| 代码新增 | `sketch/predict.py`（Qwen 标注→契约→因子）、`scripts/run_d_line.py`（D→A 下游）、`scripts/build_d_sft.py` |
| 未完成 | 训练后 D 模型精度与真实照片评测。零样本合成实测见本页开头。 |
| 结论 | D 的像素验证无法修复"仍在真实边缘上的语义交换"（corrupt 与 verified_corrupt 相同），与 13 号文档一致；C 的独立 guard 能纠正部分 held-out，但不构成统计显著 |
