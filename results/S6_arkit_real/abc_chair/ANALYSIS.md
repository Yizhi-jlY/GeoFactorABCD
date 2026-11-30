# ABC 端到端对比 — 真实 ARKitScenes chair 场景（2026-12-01）

## 实验设置（严格 GT 分离）

- **数据**：ARKitScenes 3DOD 真实场景 `40753679`，3 把 chair（GT 来自 obbAligned，米制）。
- **场景构造** `scripts/build_arkit_scene.py`：
  - q0 初始化两档：`qwen`（Qwen3-VL-4B 直接尺寸预测 [0.64,0.95,1.0] m，MAPE 0.14）与
    `prior`（类别尺寸先验）。**GT 尺寸/中心从未进入 q0**（`gt_size_leaked_to_init=false`）。
  - 观测：4 帧真实 RGB + 深度反投影 points（13 个因子，含 1 帧 guard）+ traj 相机位姿 +
    地面接触 floor 先验。深度点用 GT box 投影圈定 ROI（**仅提供定位/深度带，非尺寸**）。
  - GT 只在 `gt` 字段，供 `evaluate.sizes` 评测。
- **协议**：`configs/p1_cover.json`；方法 `run_benchmark.METHODS` = depth_box / category_prior /
  A / B-random / B-confidence / B / C。驱动 `scripts/run_arkit_abc.py`。
- **性质声明**：这是**受控管线验证**，带 oracle 定位（GT box 用于观测 ROI）。MAPE 是几何上界，
  **不是端到端自主系统成绩**；Level-M（米），不与 Level-V accuracy 混排；单场景，非论文主表。

## 结果（MAPE，%，越低越好）

| method | qwen 初始化 | prior 初始化 |
|---|---:|---:|
| depth_box（初始，无优化） | 13.85 | 9.42 |
| category_prior（初始，无优化） | 9.42 | 9.42 |
| A（全部因子） | **25.68** | 39.75 |
| B-random | 25.68 | 26.93 |
| B-confidence | 25.68 | 39.75 |
| B（信息选择） | 25.71 | **253.37**（病态） |
| C（信息+反馈） | 25.71 | 253.37 |

逐轴（qwen/A）：L 22.06 / W 25.80 / H 29.18；within-10% 22.2%；coverage 100%。

## 核心发现（全部为真实负结果，如实保留）

1. **A/B/C 全部劣于无优化的初始值**：qwen 初始化下初始 MAPE 13.85%，A 优化后反而升到
   25.68%。这与合成集上"A 18.8%→14.9% 仍劣于 category_prior 12.2%"的结论**同向且更严重**：
   真实数据上几何优化把尺寸系统性推大（逐物体 pred 普遍比 GT 大 20–50%）。
2. **尺寸膨胀来自单侧深度观测 + ROI 混叠**：深度图只能看到物体朝向相机的一面，反投影点云
   的 extent 小于真实 box；但优化器在 yaw/深度耦合下把 L/W/H 同时放大以覆盖点云残差，
   三轴误差接近（如 0.19/0.19/0.19）说明是各向同性膨胀，而非某一轴可辨识。
3. **B 信息选择在弱观测下会病态发散**：prior 初始化下 B 把一把椅子拟合成
   `[0.07, 14.58, 0.90]` m（宽度顶到 bounds 上限 15m），MAPE 253%；而 B-random 稳定在 26.9%。
   这是信息选择策略选到病态因子子集导致的真实方法缺陷，与合成集"B 小优于 A"相反。
4. **C 反馈 0 动作**：两档初始化下 C 与 B 完全相同，guard 损失未触发修复。原因：误差是
   **系统性尺寸膨胀**（连续量），而 C 的离散修复动作（因子翻转/重关联）没有对应目标——
   与合成集"C 在无关联错误时接受率 0"一致，说明 C 的编辑空间不覆盖这类偏差。
5. **证据选择在本场景几乎无差异**（qwen 初始化下 B-random/B-confidence/A 均 25.68%）：
   仅 13 个因子、3 个物体，选择空间太小；信息增益与随机不可分。

## 与项目机制的呼应

- 复现并强化了 **A 线核心问题**：无尺度/单侧深度下的绝对尺寸恢复失败，几何优化劣于类别先验。
- 暴露了 **B 线风险**：监督/信息选择训练前必须先解决病态子集发散（bounds/正则）。
- 说明 **C 线下一步**：需要引入连续量修正动作（尺寸缩放残差）而非仅离散因子翻转。
- 支持用户核心动机：需要针对"深度轴不可辨识 + 尺寸膨胀"做机制改进，而非堆模块。

## 复现命令

```bash
python scripts/build_arkit_scene.py --video-dir <ROOT/40753679/40753679> \
  --annotation <ROOT/40753679/40753679/40753679_3dod_annotation.json> \
  --out results/S6_arkit_real/abc_chair/scene.json \
  --init qwen --qwen-pred "0.64,0.95,1.0" --only-chair --n-views 4
python scripts/run_arkit_abc.py --scene results/S6_arkit_real/abc_chair/scene.json \
  --prior results/S6_arkit_real/gt_size_audit.json --config configs/p1_cover.json \
  --out results/S6_arkit_real/abc_chair/run
python scripts/vis_arkit_abc.py --scene results/S6_arkit_real/abc_chair/scene.json \
  --run results/S6_arkit_real/abc_chair/run/report.json \
  --out results/S6_arkit_real/abc_chair/vis
```
