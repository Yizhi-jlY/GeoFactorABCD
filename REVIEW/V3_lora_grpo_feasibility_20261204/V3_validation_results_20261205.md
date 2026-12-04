# V3 模块验证结果（2026-12-05）

## 验证结论

V3 户型图输入、锚点解析、单一米制尺度融合和逐物体尺寸应用的代码契约已完成验证。未使用办公室家具实测值、办公室测量照片或 sealed evaluator。此验证不等于 Office 235 的准确率评测。

## 自动化测试

在 LF2 的 `/home/jlyao/local/geofactor/venv` 中运行：

`python -m unittest discover -s v3_validation_source/tests -p 'test_*.py' -v`

14 项全部通过，覆盖：

- 显式单位解析、轴向映射、面积-only/低置信锚弃权和同轴尺寸冲突；
- 直接调用 V2.1 房间墙面对求解器的合成房间几何 smoke；
- Qwen 读取的双锚尺寸写入私有配置，再经冻结 VGGT 点云墙面对 solver 与共享尺度应用；
- Qwen 请求由 V2.1/V2.5 唯一物体 ID、VGGT 相对 L/W/H、公共训练集先验和房间配置生成；
- 用户输入长-only、宽-only、双锚时都使用同一个全局比例尺；
- Qwen 从户型图候选填充运行私有配置，并调用房间锚路由接口；
- 家具先验尺度估计按 `physical_object_id` 去重；
- 房间锚与家具先验一致时按 CI/可靠性融合，明显冲突时不强行平均；
- 不完整房间范围/部分可见家具会降低融合权重；
- 相对边长乘同一个比例尺后生成每个对象的 L/W/H 与轴线段，并写冻结哈希。

`run_scene_interaction_pipeline.py --help` 与 `run_metric_scale.py --help` 也通过。

## 真实 Qwen 图像输入 smoke

用 Qwen3-VL-4B-Instruct base checkpoint（revision `ebb281ec70b05090aa6165b016eac8ec08e71b17`）对程序绘制的合成户型图进行一次真实图像推理。Qwen 输出并通过单位/置信度验证的两个锚点为：

- 长轴：4.80 m；
- 短轴：3.00 m。

结果为 `PASS`，原始输出位于 LF2：`/home/jlyao/local/geofactor/runs/officeblind_v3_qwen3vl_20261205/qwen_floorplan_vision_smoke_v3/floorplan_vision_smoke.json`。测试直接调用 V3 worker 的户型图分支；本次用 base 模型，不使用未通过训练 gate 的 pilot adapter。

同一合成房间点云经现有 V2.1 墙面对求解器验证：长宽双锚估计为约 `1.00014 m/VGGT unit`（合成真值 1.0）。完整的 Qwen 候选→私有锚点配置→冻结点云 solver→融合/逐物体应用路径也通过。单长只得到门窗跨度的 partial/low-confidence 诊断；单宽在没有两组可交叉验证的完整墙面对时弃权。这是预期的完整度门控；有可用家具先验时，统一尺度模块会采用先验候选并报告来源/置信度，否则保持 relative-only。

## RL pilot 状态

30 步公共训练集 pilot 使用 5 个场景/30 张图。记录为 4 个梯度更新、10 个正确饱和组、16 个错误零方差组，状态为 `V3_GRPO_P0_INCOMPLETE_REWARD_OR_GRADIENT_GATE`。该 adapter 没有晋升，不声称准确率提升；P0 v4 通过只说明多模态 LoRA/梯度链路可运行。

## 边界

这次验证使用合成户型图和合成尺度 route fixture；没有用 Office 235 图片运行新 adapter，没有打开办公室家具实测或 sealed evaluator。真实复杂户型图的 OCR/尺寸线识别率和实际房间点云的完整度仍需按房间验证。若单位缺失、维度文字不明确或房间墙边界不完整，V3 应输出诊断/低置信度或 relative-only，不猜测精确尺度。
