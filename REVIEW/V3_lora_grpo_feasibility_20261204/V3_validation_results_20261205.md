# V3 模块验证结果（2026-12-05）

## 验证结论

V3 户型图输入、锚点解析、单一米制尺度融合和逐物体尺寸应用的代码契约已完成验证。未使用办公室家具实测值、办公室测量照片或 sealed evaluator。此验证不等于 Office 235 的准确率评测。

## 自动化测试

在 LF2 的 `/home/jlyao/local/geofactor/venv` 中运行：

`python -m unittest discover -s v3_validation_source/tests -p 'test_*.py' -v`

16 项全部通过，覆盖：

- 显式单位解析、轴向映射、面积-only/低置信锚弃权和同轴尺寸冲突；
- 直接调用 V2.1 房间墙面对求解器的合成房间几何 smoke；
- Qwen 读取的双锚尺寸写入私有配置，再经冻结 VGGT 点云墙面对 solver 与共享尺度应用；
- Qwen 请求由 V2.1/V2.5 唯一物体 ID、VGGT 相对 L/W/H、公共训练集先验和房间配置生成；
- Qwen直接询问细分类别的典型/合理尺寸区间，并把不确定范围转为 log prior；
- 没有房间锚时，使用 Qwen 先验和 VGGT相对边长得到低置信的统一尺度估计；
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

结果为 `PASS`，原始输出位于 LF2：`/home/jlyao/local/geofactor/runs/officeblind_v3_qwen3vl_20261205/qwen_floorplan_size_prior_smoke_v12/floorplan_vision_smoke.json`。测试直接调用 V3 worker 的户型图和家具先验分支；本次用 base 模型，不使用未通过训练 gate 的 pilot adapter。

同次 smoke 直接询问 Qwen 三种普通办公家具的尺寸范围，并选择三件合成物体为先验支持。书桌 prior key `ordinary_office_writing_desk` 的置信度 0.85，典型 L=[1.20,1.40] m、W=[0.60,0.80] m、H=[0.70,0.85] m，宽松范围 L=[1.00,1.60] m、W=[0.50,0.90] m、H=[0.60,0.95] m；办公椅置信度 0.80，储物柜置信度 0.70。所有区间明确标为 Qwen 一般知识 elicitation，不是办公室实测或经验样本。

还将这三组真实 Qwen 输出接入无房间锚的 prior-only solver。合成 VGGT 相对边长由这些区间的典型中值按测试用 s=0.5 构造；求解器返回约 0.5 m/VGGT unit，三物体共享该比例尺，置信度为 low。这个测试验证数值流程自洽，属于用 Qwen 先验构造的合成闭环，不是独立准确率证据。冻结清单在 LF2 `qwen_size_prior_scale_smoke_v4/metric/V3_METRIC_PREDICTIONS_FROZEN.json`，SHA-256 `716960aebdfcdfcd6ebdbebb7e735284636c4c96f30b92e4d6aa97e763e77cdd`。

同一合成房间点云经现有 V2.1 墙面对求解器验证：长宽双锚估计为约 `1.00014 m/VGGT unit`（合成真值 1.0）。完整的 Qwen 候选→私有锚点配置→冻结点云 solver→融合/逐物体应用路径也通过。单长只得到门窗跨度的 partial/low-confidence 诊断；单宽在没有两组可交叉验证的完整墙面对时弃权。这是预期的完整度门控；有可用家具先验时，统一尺度模块会采用先验候选并报告来源/置信度，否则保持 relative-only。

## 用户澄清后的尺度测试修正（2026-12-05）

上面的 1.00014 m/VGGT unit 是一份合成矩形点云的单元测试结果，测试设定的真值就是 1.0。它没有使用 Office 235 的长宽，因此不能代表办公室尺度；此前把它和 Office 235 约 2.8 的尺度并列展示容易造成误解。

已将后续墙面对测试改为使用用户确认的 Office 235 锚点：长 4.770 m、宽 3.035 m。合成 VGGT 坐标按测试真值 2.8 m/VGGT unit 构造，求解断言以 2.8 为目标，且用可放入该房间的家具相对边长检查米制尺寸换算。Office 235 的实跑仍单独使用真实 V2.5 几何与这两项输入，不会用此合成断言替代真实结果。

修正后的 LF2 测试包含 27 项单元/集成检查；其中包括 Qwen 按细分类别生成尺寸先验、场景级公开训练集隔离、米制 Viewer 输入标注、可见性传递、融合置信度校准、RL 探索与基座任务分工、默认开启米制尺寸标签、基座 Qwen 支持集合恢复，以及 evaluator 输入冻结时排除房间校准尺寸作为独立评测目标。

GPU 准入现按单卡剩余显存选择并锁定设备；不以利用率作为拒绝条件，也不会因另一张卡正在运行而阻塞本次任务。训练和推理仅在不同的合格设备上并行。

## RL pilot 状态

30 步公共训练集 pilot 使用 5 个场景/30 张图。记录为 4 个梯度更新、10 个正确饱和组、16 个错误零方差组，状态为 `V3_GRPO_P0_INCOMPLETE_REWARD_OR_GRADIENT_GATE`。该 adapter 没有晋升，不声称准确率提升；P0 v4 通过只说明多模态 LoRA/梯度链路可运行。

## 边界

这次验证使用合成户型图、合成尺度 route fixture 和合成家具对象；没有用 Office 235 图片运行新 adapter，没有打开办公室家具实测或 sealed evaluator。真实复杂户型图的读数准确度、Qwen家具区间的泛化性和实际房间点云完整度仍需逐房间验证。若单位缺失、维度文字不明确或墙边界不完整，V3 应输出诊断/低置信度或 relative-only，不猜测精确尺度。
