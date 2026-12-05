# V3 多视角几何候选：VGGT-SLAM 2.0

本模块是 V3 冻结预测后的可选几何候选流程。它不覆盖基线预测，也不把像素自洽误差解释为家具真实尺寸准确率。

## 算法用途

VGGT-SLAM 2.0 为每个子图恢复点图和相机，再以重叠子图之间的 SL(4) 约束优化全局相机/地图一致性。GeoFactor 的适配层重用原 V3 的 23 个 RGB 视角，并以原预测相机中心排序输入流；排序仅用于相邻帧组织，不把 V3 相机位姿当作 VGGT-SLAM 的位姿答案。SLAM 输出与原 V3 几何通过相机中心做鲁棒 Sim(3) 对齐，然后在对象掩膜、遮挡和 Qwen 关系证据下筛选点云并拟合对象候选框。

首个实验关闭 SALAD 回环检索，只运行相邻重叠子图的 SL(4) 图优化。回环模块和鱼眼/径向镜头参数没有在本实验中启用；原始图像也没有可用的镜头畸变元数据。因此，不能将直线 Canny 边缘当作强几何约束。

## 运行顺序

所有输入路径应指向已授权的 V3 冻结预测、普通图像/视频派生帧、SAM 掩膜、关联结果和 Qwen 关系结果。家具真实尺寸和 sealed evaluator 数据不得挂载到推理环境。

1. 运行 `code/v3_geometry/run_vggt_slam_refinement.py`，生成独立的点图与相机候选，并冻结 SHA-256。
2. 运行 `code/v3_geometry/refine_v3_objects_from_slam.py`，在冻结 SLAM 点图上按多视角 SAM 掩膜和可见性证据重拟合对象几何；Qwen 关系只用于可见性、遮挡、支撑等定性约束，不作为家具尺寸来源。
3. 运行 `code/evaluate_v3_reprojection_consistency.py`，使用同一组候选相机/点图分别投影原始对象框和更新框。比较两者时只允许对象框不同，相机、深度图、RGB 和 SAM 掩膜必须相同。
4. 运行 `code/v3_geometry/gate_v3_geometry_by_reprojection.py`。先比较固定相机下的全局掩膜一致性损失和可见匹配率；损失至少改善 1 px 且匹配率下降不超过 5 个百分点时，保留几何连贯的整套候选框，并同时列出逐对象/逐轴退化项。否则逐轴回退：只有 L、W 两轴都通过时才采用候选水平中心和朝向；H 单独通过时只更新垂直中心与高度；未通过或证据不足的轴沿用冻结基线。门控阈值固定记录在输出报告中，不读取隐藏真值。

## 畸变处理和指标解释

`visible_matched` 的主判断是投影线段采样是否位于同一 SAM 实例掩膜内或紧邻掩膜，并用 VGGT 深度图将遮挡点作为删失证据。RGB/Canny 和边界距离只作诊断；没有镜头标定时，不要求弯曲轮廓与针孔模型下的直线投影贴合。逐轴组合损失为“边线掩膜占据距离中位数 + 掩膜容差 × (1 − 可见匹配率)”。

这些是图像空间的重投影一致性指标，主要用于定位相机、物体中心/方向/范围、实例关联、遮挡或掩膜问题。SAM 掩膜不是人工点位真值；低误差不等于真实尺寸准确。只有预测冻结后才允许运行独立 evaluator；评测结果不得回流调门控阈值。

## 关键输出

- `geometry_vggt_slam.npz`、`camera_poses_vggt_slam.json`：SLAM 几何候选。
- `predictions_metric.json`：几何后处理候选及其近似米制标签。
- `projection_by_edge.csv`、`projection_by_object_axis.csv`、叠加图：逐边、逐物体/轴的图像证据。
- `reprojection_geometry_gate.json`：逐物体去留依据。
- `V3_METRIC_PREDICTIONS_FROZEN.json` 与 SHA sidecar：最终候选冻结清单。

V1、V2.1、V2.5 和 V3 基线冻结结果均保持只读。候选若未通过门控，不会替换基线对象几何。

## 上游实现

- VGGT-SLAM 2.0：MIT-SPARK 官方实现，RSS 2026，BSD-2-Clause。
- VGGT：facebookresearch 官方实现与公开 VGGT-1B 权重。

使用前应从上游仓库固定一个 commit，并在实验输出中记录 commit、权重 SHA-256、PyTorch/CUDA/GTSAM 版本和所有命令行参数。
