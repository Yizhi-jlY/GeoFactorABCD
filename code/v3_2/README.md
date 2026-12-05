# GeoFactor OfficeBlind V3.2 — 自动米制尺度与逐物件审阅

V3.2 is the versioned release of the final V3.1 metric and geometry workflow. It preserves the V3.1 algorithms and frozen inputs, while writing newly generated candidates and reviews with V3.2 protocol IDs, output paths, and versioned freeze names. The V3.1 source tree and frozen results remain unchanged, and V3.2 readers accept V3.1 frozen candidates for replay. This release does not claim a new Qwen/SAM/UniDepth/VGGT image-inference run or a new independent-test score.

Office235 labels are authorized development data. Any scale correction fitted on them and every resulting error score are in-sample development results (`independent_test_result=false`). No independent test set has been run in this release.

## 自动米制尺度

`mapanything_metric_scale.py` 在冻结 V3.x 场景上调用官方 MapAnything Apache 版本做 RGB-only metric reconstruction。图像按横/竖视场分组，分别与输入场景相机中心拟合 m/VGGT unit，再用等权几何中位数组合成一个点尺度；输出组间消融和每相机残差。推理不会读房间长宽、户型图或家具实测值。

`image_only_metric_candidate.py` 可把 MapAnything 的分视场相机轨迹重新对齐到当前输入场景的相机框架，避免沿用来自不同几何候选的旧对齐结果。`qwen_general_furniture_priors.py` 用本机 Qwen3-VL 询问类别级 L/W/H 通用先验；`qwen_prior_metric_scale.py` 让每个 `physical_object_id` 只贡献一次证据，并用稳健对数尺度目标求一个全局 VGGT→米制比例。

Office235 经用户授权作为开发集，可用于学习一个全局尺度修正。该修正只适用于当前开发流程；相应输出明确标记为开发拟合，不能当成独立测试精度。独立测试集仍需单独保留。

有户型图时，`floorplan_metric_scale.py` 让 Qwen 读取图上明确标注的线性尺寸，再与完整的 V3 房间跨度配准。只有面积、没有尺寸线、尺寸轴无法判断，或 V3 房间跨度不完整时，模块不输出可采纳的尺度。`metric_scale_workflow.py` 优先使用已接受的户型图锚点，其次使用 Qwen 家具先验，最后使用 MapAnything 图像尺度。不同路线冲突时会保留冲突诊断，不做无条件平均。Office235 本轮没有户型图输入，因此此分支完成了代码与单元测试，但没有在办公室照片上实际运行。

无户型图时可运行：

```powershell
python code/v3_2/qwen_general_furniture_priors.py --out <new-prior-directory> --log <new-log.jsonl>
python code/v3_2/qwen_prior_metric_scale.py --geometry-root <frozen-V3.2-geometry> --prior-root <frozen-Qwen-priors> --out <new-candidate>
```

有户型图且 V3 房间跨度已完成完整度审核时可运行：

```powershell
python code/v3_2/floorplan_metric_scale.py --floorplan-image <plan-image> --room-geometry <complete-V3-room-spans.json> --out <new-floorplan-route>
python code/v3_2/metric_scale_workflow.py --geometry-root <frozen-V3.2-geometry> --floorplan-route <new-floorplan-route/scale_route_floorplan.json> --qwen-prior-root <optional-Qwen-prior-candidate> --image-only-root <optional-MapAnything-candidate> --out <new-workflow-candidate>
```

Office235 开发集学得的尺度修正保存在独立校准文件中，只在显式传入 `--scale-calibration` 时使用；未校准 Qwen 先验也可独立运行。校准候选统一写 `office235_development_labels_used_for_scale_tuning=true`，审阅结果的 `independent_test_result=false`。

## 多视角几何修正

`refine_v3_objects_from_slam.py` 使用留一来源组的跨视角掩膜投影筛除错误点，并增加对称的 3D 框投影/SAM 掩膜轮廓门控。它不再只惩罚投影到掩膜外的点，也检查 3D 框是否漏掉可见掩膜轮廓。裁切视角可约束可见轮廓，遮挡视角不会被当作完整尺寸证据。

平面类别用正视图中的掩膜长宽比例约束框形。显示器还使用 Qwen 的“活动屏幕可见”描述，只在相应视角估计屏幕外框，并排除后壳、支架和底座。平面类别逻辑不会修改房间全局比例尺。

`metric_dimensions.py` 统一选择相对尺寸来源：若某轴的重投影几何已接受，就使用 `dimensions[axis].observed_extent_relative`；否则保留原始相对边长。尺度适配器、轴线段和逐物件审阅共享该字段，避免旧字段覆盖新 3D 框。

## 全物件误差审阅

预测冻结后运行 `all_object_error_review.py`，它先校验 SHA-256，再读取指定的开发集或评测数据。脚本不会改动预测文件。每个预测物件都保留一行，并列出 L/W/H 相对边长、米制预测、真实值、绝对误差和 MAPE；另有来源字段说明采用了哪种 3D 几何尺寸。映射歧义、未测量或轴不匹配的条目保留空误差，不补造真实值。

```powershell
python code/v3_2/all_object_error_review.py `
  --prediction-root <frozen-V3.2-candidate> `
  --ground-truth-root <development-or-postfreeze-evaluation-root> `
  --postfreeze-identity-map <optional-reviewed-identity-overrides.csv> `
  --out <new-review-directory>
```

报告同时给出逐物件 MAPE、对象宏平均 MAPE、逐轴宏平均 MAPE、MAE、RMSE 与真实值覆盖率。Office235 报告明确标记为开发结果；房间尺寸若用于校准，不纳入家具误差。每份报告和 CSV 都带 SHA-256 冻结清单。

## MapAnything 来源

MapAnything 的 Apache 代码与 checkpoint 说明见[论文与项目页](https://map-anything.github.io/)及[官方代码](https://github.com/facebookresearch/map-anything)。
