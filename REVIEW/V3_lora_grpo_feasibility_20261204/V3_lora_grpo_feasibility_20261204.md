# GeoFactor OfficeBlind V3：Qwen3-VL LoRA/GRPO 可行性与训练门禁

## 目标与模型职责

V3 从已冻结的 V2.5 分支出发；当前先验证房间关系、遮挡/可见性、漏检候选和尺度证据选择能否经 LoRA + group-relative RL 学习。Qwen3-VL 不直接编造米制尺寸、VGGT 比例尺或自由三维坐标。它负责辨认证据、候选轴和支持物体；物理模块负责尺度、边长、位置与朝向计算。

米制模式分为：

1. **有房间锚点：**户型图或用户提供房间长、宽之一或两者。按 `room_length`、`room_width`、`both` 分开记录。识别器建议尺寸文字与墙轴的对应，确定性锚定模块根据实际点云/房间几何估计 m/VGGT unit。单一锚点仍可给出比例尺，但必须保留对应轴及其不确定度。
2. **没有房间锚点：**Qwen 只选择可见且有足够几何证据的不同 `physical_object_id`；尺寸分布来自公开训练切分，鲁棒对数尺度求解器每个对象只计一次，L/W 可交换但 H 固定，并给 bootstrap 区间。证据不足时输出 approximate/low-confidence 或 relative-only abstention。结果不标为实测。

两路线之后可按残差和不确定度诊断/融合；明显冲突时保留冲突，不强行给精确数值。

## 当前环境与训练状态

- Qwen3.5 checkpoint 在检查过的标准模型路径中未发现；按用户最新要求使用 LF2 已部署的 Qwen3-VL-4B-Instruct，revision `ebb281ec70b05090aa6165b016eac8ec08e71b17`。
- LF2 venv：Torch 2.15.0+cu132、Transformers 5.24.1、PEFT 0.22.0；TRL 未安装。当前 P0 使用自定义 clipped group-relative sequence-mean log-probability 更新。它是兼容性 smoke，不等同于 TRL GRPO 正式实现。
- 用户已授权 Qwen3-VL LoRA/RL。训练都在隔离目录中运行，并有 32 GiB 单卡 free-memory admission、共享锁和等待策略。
- 首次 P0 加载了模型，但在生成前因启动参数缺少 `temperature`/`top_p` 而退出；没有执行梯度步，也没有产生 adapter。已修正 CLI 默认值，使用新输出目录重启。日志/输出必须分开读取，不复用失败目录。
- P0 v2 已完成模型/图像输入、LoRA 注入、反向传播和保存；峰值显存 13.482 GiB，rank 8 可训练参数 5,898,240。关系任务四条 completion 奖励相同（std=0），没有更新；prior 与房间锚点各做了一次更新。按当前严格门禁仍不通过。v2 的早期清单曾按“至少一步成功”错误标为 `P0_COMPLETE`，此处明确覆盖其解释：不能视为门禁通过或准确率结果。
- P0 v3 的关系任务完成一次非零梯度更新（峰值显存 12.493 GiB）；家具先验组四次都选择 `relative_only`，但训练目标仍残留一个不可支持的 object ID，组内 reward 无方差；锚点组四次都正确回答、尺度误差极小，属于 reward 饱和而非学习失败。已修正相对-only 的目标、饱和正确组判定，并保留“错误零方差组不通过”的门槛。
- P0 v4 使用 `train_data_v5/` 和新输出 `p0_grpo_smoke_v4/`，现已通过：3 个任务组各生成 4 条 completion；关系任务组有 reward variance 并完成一次 LoRA 梯度更新，rank 8 可训练参数 5,898,240；先验与房间锚点组都正确饱和，无更新是预期结果。峰值显存 12.493 GiB，退出码 0。它验证训练通路，不代表准确率提升。
- 独立的 30 步公开训练 pilot 已完成：4 个梯度更新、10 个全员正确的饱和组、16 个错误的零方差组，状态 `V3_GRPO_P0_INCOMPLETE_REWARD_OR_GRADIENT_GATE`。adapter 保留为实验产物，不晋升为 V3 最终模型；这一结果没有读取 Office 235 或 sealed evaluator 数据，也没有进行准确率评测。
- 真实 Qwen3-VL-4B 视觉 smoke 读取了程序绘制的户型图：成功返回长轴 4.80 m、短轴 3.00 m，两条尺寸线对应正确；这次用了 base checkpoint，不是未通过 gate 的 pilot adapter。输出在 `qwen_floorplan_vision_smoke_v2/`。
- V3 当前已有直接户型图图像输入：Qwen 读取显式标注及尺寸线并返回候选值/轴向/置信度；几何 solver 用实际冻结 VGGT 点云运行长、宽或双锚尺度路线。该 plan route 会与独立家具先验路线比较；一致时按CI/可靠性融合，差异显著时输出冲突并弃权。物理关系阶段先处理支撑补高/位置朝向，再把所有 L/W/H 应用到同一米/VGGT单位。

## 训练数据与隔离

- 数据只取公开 ARKit10 的 train split：5 个 scene、30 张 RGB。bundle SHA-256 为 `8787d6f8c8d1bd75ae2c45add779f6fe38bd697b3c69759b91ee1db56218a6ff`，30 张图逐一哈希核对通过。
- 最新 pilot 数据有 25 条投影框关系/可见性样本、5 条家具先验尺度任务（4 个 prior-supported target、1 个 relative-only abstention）、5 条合成户型锚点样本（长-only、宽-only、长宽双锚均覆盖）。公开 3D 标注只用于训练标签；关系任务框由标注投影得到，所以属于 oracle localization pilot，不是端到端检测评测。
- `TRAIN_DATA_MANIFEST.json` 明确标记 train-only；val/test、Office235 照片、办公室家具实测、sealed evaluator 均未加载。sealed 数值不进入 prompt、训练 reward、模型选择或阈值。
- 训练源与输出均在 V3 唯一路径，不改动 V2.5。
- 用户输入已有 room length/width 时优先保留；若配置为空则将 Qwen 从原始户型图读取的显式尺寸写入每次运行私有配置，调用现有 room-wall solver。若图片是面积图、缺少线性尺寸、标签/方向置信度不足或几何不完整，就不伪造唯一锚点。

## P0 结果与后续验收

P0 v4 的 manifest 确认：

- Qwen3-VL 多模态 chat-template 前缀/图像输入能完成生成和回算 log-probability；
- 发现并记录的 LoRA 目标层只在语言骨干；rank 8 可训练参数量小于底模；
- 关系任务 reward 有差异并产生有限非零梯度；家具 prior 与单长度锚点组全员正确饱和，未强造梯度；
- 峰值显存、显卡索引、单步时间、数据/模型哈希被记录；
- 冻结 adapter 前不读任何办公室隐藏测量或 evaluator 内容。

P0 通过只代表训练链路成立。30 步 pilot 仍只有五个公开训练场景，不足以证明家具尺寸、关系或定位准确率提升。后续需扩充独立公开场景 train/validation/test，并比较 V2.5、Qwen zero-shot + 物理求解、LoRA-SFT + 物理求解、LoRA-GRPO + 物理求解、确定性物理基线。

当前的 12 个 LF2 CPU/合成集成测试全部通过；额外的真实 Qwen 图像输入 smoke 通过。测试覆盖单位转换/低置信弃权、单长/单宽/双锚、先验去重、房间与先验冲突弃权、同尺度应用至每个物件及输出冻结。测试不包含真实 Office 235 家具尺寸，sealed evaluator 未打开。

## 文件位置

- 训练数据构建：`code/v3_rl/build_public_relation_sft.py`
- P0 trainer：`code/v3_rl/train_v3_relation_grpo.py`
- 公共家具先验尺度模块：`code/v3_rl/furniture_prior_scale.py`
- 先验与户型锚融合：`code/v3_rl/metric_fusion.py`
- 公开预测/先验到 Qwen 输入组装：`code/v3_rl/build_scale_evidence_request.py`
- 合成/集成测试：`tests/test_v3_metric_scale.py`
- Qwen GPU 户型视觉 smoke：`tests/manual_qwen_floorplan_vision_smoke.py`
- 实验协议：`docs/V3_LORA_GRPO_PROTOCOL.md`
- 运行日志及产物：LF2 唯一 V3 run directory（见上）。
