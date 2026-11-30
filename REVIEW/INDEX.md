# REVIEW · 唯一入口（GeoFactorABCD）

工作流规则：所有用户检查材料集中在 `REVIEW/`，本文件是唯一入口。每项任务一份权威
结论、一份权威配置、一份运行记录。未运行 ≠ 完成；失败与负结果一律保留。

更新：2026-11-30 23:40。本仓是 ABC 核心的超集，共享模块由
`scripts/sync_shared.py` 保证与 `../GeoFactorABC` 逐字节一致；D 专属目录
`geofactor/sketch/*`、`docs/10..13` 不参与同步。

## 一句话现状

四线（A/B/C/D）共用同一端到端管线；**P1 受控合成集上 A/B/C 未超过简单基线，
D 的 Qwen 零样本像素证据无效（负结果均保留）**。第三轮补齐 C 线实例重关联、
B 线 conformal 校准入口、A 线多起点、Level-V 真实数据统一契约。第四轮同步了
**checkpoint 级恢复机制**（含 5 项单测）与**只读 HF 注册表探测**，核实 ReVSI /
SpatialScore / PointArena / RefCOCO 官方入口，并纠正 Qwen-Image 的分版本许可登记。
真实度量数据与全部外部主干权重仍属授权/下载阻塞，正式实验与论文结论尚未开始。

## 状态总表

| 线 | 本轮进展 | 证据 | 状态 |
|---|---|---|---|
| A · 几何 | cover 单向轮廓残差；多起点初始化 | ABC `_bench_cover/table.md`、`results/P1_multistart/` | **已完成（含负结果）**：14.895%→15.193% |
| B · 证据 | Qwen 零样本标签已实测；split-conformal 校准已运行 | `results/P1_qwen_lf2/b/`、ABC `results/P1_calibration/` | **完成（含负结果）**：过度覆盖，弃权无 selective-risk 收益 |
| C · 闭环 | 实例重关联实现 + 3 单测；swap 对照 | `tests/test_reassoc.py`、`REVIEW/C_feedback/INDEX.md` | **完成（部分修复、不显著）**：C 60.14%→50.28%，CI 30.28–72.80% |
| **D · 标注** | **零样本 GPU 实测 + 本地契约复跑完成** | `results/P1_qwen_lf2/d/report.json`、`results/P1_d_mock_local/` | **已完成（负结果）** |
| 真实数据 | Level-M/Level-V 分层契约；CV-Bench 首个零样本评测 | `REVIEW/S4_real_data/INDEX.md` | **Level-V 完成**：20 题 accuracy 0.700（随机 0.4225） |
| **基础设施** | **checkpoint 级恢复（共享模块）+ 只读注册表探测** | `tests/test_checkpoint.py`、ABC `results/infra_checkpoint/recovery_check.json` | **完成**：两仓 43/50 项单测全通过；`rows_equal_excluding_elapsed: true` |

## D 线专项（务必如实引用）

| 检查 | 实测 |
|---|---|
| Qwen3-VL-4B-Instruct 零样本（lf2，BF16，revision `ebb281ec…`） | 9/9 次生成可解析为 JSON，7/8 个视角通过原图坐标契约 |
| 原图点 PCK@5 px | 召回 **0/15**，精确率 **0/4**，**0 个候选因子通过像素验证** |
| D→A 尺寸 MAPE | 轮廓 A 19.433%、去轮廓 A 16.013%、D→A 16.013%（4 场景，逐景相同） |
| 本地契约复跑（`--mock`，2 场景） | 4/4 视角契约通过，`d_factors=0`，`pck_recall=0`（`results/P1_d_mock_local/`） |

**结论**：零样本 Qwen 无法直接在原图像素上产出可用的几何因子；像素验证不能修复
"仍在真实边缘上的语义交换"。D 的 SFT/GRPO 训练、真实照片评测**未执行**，
不得把"链路可跑通"写成"D 方法有效"。Qwen-Image 生成式路线许可**已分版本核实**：
`2.1` / `2.1-Turbo` = `qwen-research`（仅非商业研究/评估），
`Edit-2511` / `2512` = apache-2.0；权重均未下载、未运行（详见下 §10）。

## 阶段索引

| 目录 | 内容 | 入口 |
|---|---|---|
| `00_project/` | P0 复现、测试日志、交付审计 | `INDEX.md` |
| `AUDIT_2026_11_30/` | 公式/单位/坐标系/真值泄漏审计 | `INDEX.md` |
| `A_geometry/` · `B_evidence/` · `C_feedback/` | 三线机制与消融 | 各自 `INDEX.md` |
| `D_sketch/` | D 线任务范围、契约、结果 | `INDEX.md` |
| `P1_abcd/` | 四线合成实验主表、Qwen/D 零样本 GPU 实测 | `INDEX.md` |
| `S4_real_data/` | Level-M / Level-V 统一实验基准 | `INDEX.md` |
| `_project_dashboard/` | 只读看板（localhost:8766） | `README.md` |

## 权威文件

`TASKS.md`、`docs/AI_HANDOFF.md`、`docs/BASELINE_REGISTRY.md`、
`docs/07_实验矩阵.md`、`docs/13_ABCD_统一四线实施与验收.md`、`configs/p0_abcd.json`。
本轮另需一并检查（ABC 仓同步共享）：`deploy/probe_hf_registry.py`、
`results/registry_probe/hf_probe.json`、`results/infra_checkpoint/recovery_check.json`。

## 关键结论（可复查）

1. P1 主表（n=8）：A=18.83%、B=19.09%、C=20.93%，劣于 depth_box 15.37%、
   category_prior 12.23%；H1/H2/H3 在本数据上未获支持。
2. cover 残差修正后（n=8）：A=14.92%、B=14.70%、C=15.28%，仍未超过 category_prior。
3. swap 注入后 A/B/C 全部崩溃（175–189%）；新 C 线的原子整视图重关联由独立 guard 门控。
4. Level-M（MAPE，米）与 Level-V（VQA accuracy）严禁混排；CV-Bench 的
   `target_size` 是像素面积，不是米制真值。
5. A 线多起点是负结果：按 train loss 选起点 14.895%→15.193%，`base` 0/8 被选中。
6. 首个真实数据 Baseline（Level-V，ABC 仓）：CV-Bench 20 题 accuracy 0.700
   vs 随机 0.4225，2D/Count 最弱 0.400；n=20，不构成论文成绩。
7. C-reassoc 是部分修复：注入 1 处交换后 C 60.14%→50.28%（CI 30.28–72.80%，
   与 C 重叠）；3 景改善、1 景恶化 −66.21 pp、2 景漏修、1 景选错 guard 视图，
   **H3 未获支持**。无错误 val/test 接受率 0.0（无误修），等预算 11.88 vs 12.67 次动作/景。
8. B 线 conformal 校准为负结果：目标 90% 覆盖实测 94.55–98.21%（过度覆盖），
   弃权率约 23% 但可辨识轴与弃权轴 MAPE 几乎相同（14.67% vs 14.78%），
   **弃权未带来 selective-risk 收益**（ABC `results/P1_calibration/`）。
9. **checkpoint 级恢复已验证（基础设施，非实验成绩）**：本仓通过 `sync_shared.py`
   同步 `geofactor/checkpoint.py`、`tests/test_checkpoint.py`（5 项）、
   `scripts/run_benchmark.py --checkpoint-dir`（默认关闭）。ABC 仓三阶段演示证据
   `results/infra_checkpoint/recovery_check.json`：`rows_equal_excluding_elapsed: true`。
   本仓单测由 45 → **50 项全通过**。
10. **许可与官方入口核实（更正）**：`Qwen-Image-2.1` / `2.1-Turbo` =
    `qwen-research`（仅非商业研究/评估，商用须申请，输出训练须标注 `Built with Qwen`）；
    `Qwen-Image-Edit-2511` / `2512` = **apache-2.0**（此前一并写成 `other` 属登记错误）。
    PointArena 的 `[x,y]` 像素坐标 + mask 命中契约与 D 线「原始像素坐标 → 因子」同构，
    是契约层可对齐的外部对照，但**未下载、未运行**。ReVSI / SpatialScore 官方入口
    与各数据集体积见 ABC 仓 `docs/BASELINE_REGISTRY.md` §8。

## 用户检查点（最多 3 项）

1. ARKitScenes 3DOD / 3D-FRONT / Structured3D 的数据授权（Level-M 真实主表唯一前置）。
2. 是否启动 D 的 SFT/LoRA 训练（需主干权重与 GPU 预算），以及生成式图像路线
   （许可条款已审阅完毕，可据此决策选 apache-2.0 版本还是 qwen-research 版本）。
3. 是否确认 C 线复合重关联取消 log-size 信赖域、改由独立 guard 门控这一协议变化。

## 门禁

`S6 正式实验与论文` 未开始。前置未完成前不生成排行榜或论文结论。
