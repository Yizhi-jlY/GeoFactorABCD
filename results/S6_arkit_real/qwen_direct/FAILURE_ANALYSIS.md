# ARKitScenes Qwen 直接尺寸 baseline — 失败分析（2026-12-01）

## 结果摘要

| 指标 | 值 |
|---|---:|
| 真实场景 | 10（148 个标注物体 / 13 类） |
| 场景-类别预测 | 59 |
| 成功解析 | 51 / 59（8 个模型跳过该类别） |
| **MAPE（三轴平均相对误差）** | **0.3618** |
| within-10% | 3.92% |
| coverage within-20% | 7.84% |

指标为 Level-M（米制 MAPE），不许与 Level-V accuracy 混排。样本仍小，是管线验证 + 机制观察，
**不是论文主表，也不宣称任何外部方法复现**。

## 严格 GT 隔离（用户要求）

模型输入只有：3 张确定性均匀采样的 RGB 帧 + 场景内物体类别名列表。
**没有** GT 框、obbAligned/obb 值、GT mesh、深度图、相机位姿或任何派生量进入提示。
帧采样按时间戳等距，与 GT 无关。GT 只在评测阶段读取。

## 失败模式（诚实记录）

1. **类别跳过（8/59，13.6%）**：Qwen 只输出它认为可见的类别，直接省略其余（如
   40776203 的 chair/table/tv_monitor、40776204 的 cabinet/shelf/washer）。
   `err=None` 表示不是解析异常，是模型主动不给。按契约计为失败。
2. **退化常数预测（10/51 成功项，19.6%）**：场景 40777060 有 33 个标注物体 / 13 类，
   Qwen 对 fireplace/oven/refrigerator/sink/stove/dishwasher 等输出完全相同的
   `[0.45, 0.45, 0.45]`——多类别超出模型分辨能力时退化为单一猜测。
   MAPE 高达 0.46–0.90。这是"类别名提示 + 多目标"协议的系统性缺陷。
3. **按类别误差分层**（成功解析项）：
   - 最差：tv_monitor 0.776（屏幕厚度 ~4cm 无法从 RGB 单视角判断）、stove 0.724、
     fireplace 0.659、refrigerator 0.465、sink 0.465。
   - 最好：chair 0.137、table 0.228、dishwasher 0.236、washer 0.258。
   - 规律：**薄物体（小轴占比大）与多同类歧义场景误差最高**，与 Seeing-Is-Not-Measuring
     "object size 受可观测轴约束"、本项目 A 线"深度轴不可辨识"的机制结论一致。

## 与项目机制的关系

- 这个 baseline 直接支持用户的核心动机：**纯 VLM 零样本尺寸预测不可靠（MAPE 36%）**，
  需要几何工具/联合优化/证据选择（B 线）与闭环修正（C 线）。
- 但它同时暴露一个协议问题：给"类别名列表"让模型猜尺寸，同类多物体无法区分。
  下一步应做**带 pointing 参照**（GT mask 在第一帧（R3D 风格）或 SAM3 分割）的单物体输入，
  那才是对 A/AB/ABC/ABCD 端到端公平的初始化入口；当前结果仅作为"无定位先验"的基线。

## 复现

```bash
python scripts/run_arkit_qwen_baseline.py --root <bundle> \
  --model <Qwen3-VL-4B> --out results/S6_arkit_real/qwen_direct --frames 3 --local-files-only
```
