# R3D-Bench 数据契约官方核实报告（2026-12-01）

> 本报告回应用户明确要求：核实 `metric_scale` 真实定义，不得把 SAM3D 预测 Mesh
> 的缩放参数认定为真实物体尺寸；并依据官方代码验证 gt_bboxes 定义/单位、三维坐标系
> 及变换、家具尺寸计算方式、RGB/相机位姿/标注对应、训练与测试场景独立性。
> 证据来源：官方代码 `https://github.com/facebookresearch/r3d`（lf2 克隆到
> `/tmp/data/r3d_official_code`，MIT/官方许可），数据 `facebook/r3d-bench` 的
> parquet schema 实测，QA↔bbox 数值交叉验证。**每条结论均给出可复查依据。**

## 0. 结论摘要（最重要）

**此前 `results/S5_r3d_gt/gt_size_audit.json`（2026-11-30）把
`meshes.metric_scale_*` 当作物体真实长宽高，是错误的，已作废。** 理由：

1. 数据卡 README 明文：`meshes` = "per-object **SAM3D reconstructed** meshes with
   the GLB geometry embedded (`glb` bytes)"，且 v2 changelog："31 SAM3D meshes
   rebuilt with the RGB, depth and pose of the frame the SAM3 mask comes from"。
   即这些 mesh 是 **R3D 方法运行时重建**的产物，不是 ADT 真值 mesh。
2. parquet 实测：样本行 `metric_scale_x = metric_scale_y = metric_scale_z =
   0.1217181533575058`——三轴完全相同，是一个**各向同性缩放标量**，
   不可能是物体的 (宽, 深, 高) 三个不同维度。
3. 官方代码 `r3d/pipeline/volume.py::rescale_mesh_to_obb` 显示：SAM3D mesh 被
   `scale = (obb_vol / mesh_bbox_vol)**(1/3)` 缩放后用于估体积。`metric_scale_*`
   属于这条**推理/估计**链路，不是 GT。

**真实尺寸 GT 的唯一来源是 `gt_bboxes.obb_aabb`（ADT 标注框，米）。**

## 1. gt_bboxes 定义与单位（已核实）

- 字段：`annotation_id, object_position, timestamp_ns, obb_aabb(list<double>[6]),
  obb_transform(list<double>)`。行数 1,545,306（每帧每物体一行，轨迹）。
- 官方 `r3d/data_gen/extractor/object_info.py::BBox3D`：
  `aabb_local`（即 `obb_aabb`）= `[xmin, xmax, ymin, ymax, zmin, zmax]`，
  **OBB 局部坐标系**，单位**米**。`dimensions = [x1-x0, y1-y0, z1-z0]`。
- **交叉验证（数值证据）**：以 `(annotation_id, object_position)` 聚合各帧
  `obb_aabb` 取中位数尺寸：
  - `global_how_long`（226 题）：`gt_answer == max(dimensions)`，**226/226 在 5 mm 内一致**；
  - `how_much_longer_dim`（226 题）：`gt_answer == |max_dim_1 − max_dim_2|`，**226/226 在 1 cm 内一致**。
  这直接证明 `obb_aabb` 的语义与米制单位正确，且是 QA 真值的来源。
- 注意：`how_much_taller`（224 题）用的是另一套垂直高度定义（多跳/工具链），
  单用 `max(dimensions)` 只能解释 23.2%；其真值同样源于 ADT box，不作为
  本审计的尺寸先验来源。（`global_how_long` / `how_much_longer_dim` 已足够。
  官方 `size.py` 只生成 `GLOBAL_HOW_LONG`，`gt_computation_method="bbox_longest_dimension"`。）

## 2. 三维坐标系及变换（已核实）

- `obb_transform` = 4×4 SE3，映射 **OBB 局部帧 → ADT scene 帧**。实测样本
  `det(R)=1.0`（合法旋转）。scene 帧约定：官方 `gt_oracle.py::scene_convention_box`
  中 `ey = [0,1,0]` 为竖直（**Y-up**）；`ex`/`ez` 组成重力对齐的水平面（yaw-only OBB）。
- 中心/8 角点：对局部 AABB 的中心/角点乘 `obb_transform`（官方 `BBox3D.center` /
  `get_corners`）。`height_off_ground` = scene 坐标下角点 Z 最小值（注意 Y-up 下
  该函数命名沿用旧约定，审计中以 `dimensions` 为准，不据此推断高度）。
- 深度反投影链（`build_scene.py::_lift_depth_to_3d`，官方）：
  `x_cam=(u−cx)/fx · d, y_cam=(v−cy)/fy · d, z_cam=d`，再
  `T_scene_camera = T_scene_device @ T_device_camera`，`pts_world = T_scene_camera @ pts_cam`。
  即相机内参 (fx,fy,cx,cy) + 深度 d + 位姿，得到 scene 坐标 3D 点。

## 3. 家具尺寸计算方式（已核实）

- **最长边尺寸**（`global_how_long`）：`bbox_longest_dimension` =
  ADT GT box 局部 AABB 的 `max(x1−x0, y1−y0, z1−z0)`，单位米（见 §1 验证）。
- **容积/容量**（`volume_estimation` 等，164+ 题）：
  `gt_computation_method="mesh_cavity_voxelization"`。官方 `complex.py` 取
  ADT object library 中真实 GLB（`{instance}/3d-asset.glb`），
  `functional_volume.py::compute_functional_volume` 以 **2 mm 表面体素化** +
  “开口空腔注到边缘”规则算主空腔体积（m³），×1000 得升。
  `gt_oracle.py` 注明容积真值来自 `volume_m3` = GT functional volume。
  **与数据集内的 SAM3D mesh 无关。**
- 距离类（`global_how_far*`）：`gt_computation_method="surface_to_surface"`，
  由 ADT GT box 的面到面最短距离（米）。

## 4. RGB / 相机位姿 / 标注对应（已核实）

- 数据卡 README："The RGB-D frames are not redistributed here. Obtain the ADT
  sequences from projectaria.com/datasets/adt and extract frames as described in
  the R3D code repo." → **本 HF 数据集不含 RGB 帧**。
- QA 每题用 `referenced_objects` 指向物体，并带 pointing 参考（首次出现帧的 GT mask），
  `spatial_description`/`temporal_description` 恒为 null（数据卡已核实）。
- `timestamp_ns_start/end` 给出问题时间窗；`gt_bboxes` 按 `timestamp_ns` 提供
  每帧物体框轨迹；`segmentations` 提供每帧 SAM3 mask（RLE）。
- `obb_transform` + 相机内参 + 深度 → scene 点（见 §2）。完整 VLM 工具推理需
  ADT RGB-D 帧（用户授权中，**未把测试集真值用于任何预测初始化**）。

## 5. 训练 / 测试场景独立性（已核实）

- 数据卡 README 明文："This is an **evaluation-only** benchmark — there is no
  training split; all data is in the `test` split."；config YAML 四个 config 的
  split 全为 `test`。
- 结论：**R3D-Bench 不能提供训练集**；本项目若要在其上做训练需另寻数据
  （如 ADT 原始序列按官方划分），并严格隔离。当前所有 R3D 使用均为评测/GT 分析。

## 6. 对本项目的行动项（已执行）

1. 重写 `geofactor/data/r3dbench.py` → `CONTRACT_VERSION=r3dbench-1.1`，新增
   `bbox_dimensions` / `longest_dimension`，显式声明 `metric_scale_*` 非 GT、
   evaluation-only、GT 来源。
2. 重写 `scripts/audit_r3d_gt.py`：尺寸 GT 改从 `gt_bboxes.obb_aabb` 取，
   发布前强制 QA↔bbox 交叉验证（<98% 即中止，拒绝发布伪 GT），并记录
   SAM3D mesh scale 各向同性诊断。
3. `tests/test_r3dbench.py` 新增 4 项契约测试（obb 语义、异常输入、GT 来源、非 GT 声明）。
4. 重新生成 `results/S5_r3d_gt/gt_size_audit.json`（含 `correction_note` 覆盖旧结论）。
5. 更新 `docs/BASELINE_REGISTRY.md`、`REVIEW/S4_real_data/INDEX.md`、两仓 `TASKS.md` 与记忆。

## 7. 复现命令（lf2）

```bash
# 官方代码
export http_proxy=http://127.0.0.1:7890 https_proxy=http://127.0.0.1:7890
git clone --depth 1 https://github.com/facebookresearch/r3d.git /tmp/data/r3d_official_code
grep -rn 'metric_scale' /tmp/data/r3d_official_code/r3d
sed -n '1,125p' /tmp/data/r3d_official_code/r3d/data_gen/extractor/object_info.py

# 交叉验证 + 重生成审计
cd ~/Desktop/GeoFactorABCD
.venv/bin/python scripts/audit_r3d_gt.py \
  --root /tmp/data/public/facebook_r3d-bench \
  --out results/S5_r3d_gt/gt_size_audit.json
```
