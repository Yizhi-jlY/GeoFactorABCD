# ARKitScenes 3DOD 真实数据契约核实（2026-12-01）

> 回应最高优先级：Level-M 真实三维度量。两个真实场景已下载到本地
> `C:/Users/JLY/Desktop/房屋/ARKitScenes_2scenes/`（40753679: 560 帧、40753686: 473 帧，
> 共 228 MB / 3108 文件），含 RGB(lowres_wide)、深度(lowres_depth)、内参(.pincam)、
> 位姿(.traj)、3dod 标注 JSON、mesh PLY。**官方下载脚本无需登录凭证**（本地实测，
> docs-assets.developer.apple.com），因此 ARKitScenes 不再是"授权阻塞"——此前登记需更正。

## 1. 标注字段与单位（依官方代码逐项核实）

证据：官方 `apple/ARKitScenes` 仓库 `threedod/benchmark_scripts/utils/tenFpsDataLoader.py::extract_gt`
与 `show_3d_bbox_annotation.py`；本地克隆 `/tmp/data/arkitscenes_code`。

- `data[]`：每物体一个 dict，`label`（类别）、`uid`、`segments`（框）。
- `segments.obbAligned`：**官方评测使用的框**。
  - `axesLengths` = 物体对齐坐标下的**全尺寸**（米），例：table `[1.2003, 1.2072, 0.7676]` m。
  - `centroid` = 世界坐标中心（米），`normalizedAxes` = 3×3 旋转（world 帧）。
  - 官方 `extract_gt` 读 `obbAligned` 并用 `compute_box_3d(size, center, rot)` 生成 8 角点，
    输出 `(x,y,z,dx,dy,dz,theta)` bbox，与点云同处 world coordinate。
- `segments.obb`：**未对齐的预处理框**，`axesLengths` 是**厘米**量级（table `[120.72, 76.76, 120.03]`），
  轴顺序与 obbAligned 不同（排序后一一对应：120.72cm↔1.2072m、76.76cm↔0.7676m、120.03cm↔1.2003m）。
  **不得把 obb.axesLengths 当成米制尺寸**。
- 结论：真实家具尺寸 GT = `obbAligned.axesLengths`（米），已写入
  `geofactor/data/arkitscenes.py::load_3dod_json`（返回 `size_m` 与 world 角点）。

## 2. 相机/图像/深度/坐标系

- 目录：`{sid}_frames/{lowres_wide, lowres_depth, lowres_wide_intrinsics}` + `{sid}.traj`
  （本下载变体；官方 README 另列 `color.traj/color_intrinsics/wide/depth_densified`，为不同 asset 变体）。
- 内参 `.pincam`：`width height fx fy cx cy`（实测 `256 192 212.027 212.027 127.933 95.9333`）。
- 位姿 `.traj`：每行 `timestamp tx ty tz qx qy qz qw`；`quaternion_to_pose` 转 world→camera rotvec。
- 深度 PNG：uint16 毫米（官方 DATA.md）；RGB uint8 三通道。文件名以时间戳索引，需按
  时间戳对齐 RGB/depth/intrinsics/pose（本脚本用文件名时间戳键）。
- 点云由内参+位姿把深度反投影到 world coordinate（官方 `accumulate_wrapper`）；
  GT box 同处该 world coordinate。**训练/预测不得使用该 GT**。

## 3. GT 分离契约（防泄漏）

- `scene_from_annotations` 强制：位姿必须来自 `.traj`（拒绝占位零位姿）；物体状态 `q` 只能经
  `init_q` 由感知阶段填入，**不得从 GT 角点派生**；GT 尺寸/中心只在 `gt` 字段供评测。
- 这正是用户要求"不允许将测试集真值框/真值家具尺寸或派生信息用于预测初始化"。

## 4. 当前规模与下一步

- 2 个场景、每场景 5 个标注物体（标注完成度约 2%，`percentComplete` 2.1%）：
  table 1、tv_monitor 1、chair 3（两场景同构）。**样本极小，只能做管线验证，不是论文主表**。
- 已完成：真实 loader + GT 尺寸审计（本轮）。
- 待做：按 1→10→50-100 场景扩大（官方 `download_data.py 3dod --split Training --video_id <id> --download_dir ...`）；
  RGB+depth 接入 Qwen 直预测 baseline 与 A/AB/ABC/ABCD 端到端；逐家具长宽高/厘米误差/覆盖率/失败案例；
  原图+预测分割+关键点+3D 框+户型约束可视化。

## 5. 复现命令

```bash
# 真实 GT 尺寸审计（本地 CPU，无需 GPU）
python scripts/audit_arkit_gt.py \
  --root C:/Users/JLY/Desktop/房屋/ARKitScenes_2scenes \
  --out results/S6_arkit_real/gt_size_audit.json
```
