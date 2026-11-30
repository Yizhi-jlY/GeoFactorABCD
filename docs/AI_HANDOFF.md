# AI_HANDOFF（2026-11-30 第二轮）

课题 GeoFactorABCD。工作流 v2.2；入口 README、AGENTS.md、docs/00–13。

## 本轮实际完成

1. **共享管线补齐**（与 ABC 同源）：`render.py`（z-buffer RGB/深度/实例，近平面裁剪、K 随分辨率缩放）、
   `world.py`（可见性约束的场景/相机采样）、`perception.py`（反投影→有向盒→轮廓 IoU 粗搜索）、
   `silhouette.py`（轮廓签名距离）、`associate.py`（跨视图跟踪 + 平面 RANSAC + 角点配对）、
   `plan.py`（户型渲染/解析/尺度来源标注）、`compile_factors.py`、`calibrate.py`、`benchmark/`。
2. **D 线**：`sketch/predict.py`（Qwen→严格契约→候选因子）、`scripts/run_d_line.py`、`scripts/build_d_sft.py`。
3. **实验**：P0 完全复现（9+8=17 → 现 31 tests 全通过；D 合成链路数值与 docs/13 完全一致）；
   P1 受控合成集 24 场景（10/6/8），见 `REVIEW/P1_abcd`。
4. **部署**：`deploy/setup_server.sh`、`deploy/run_on_server.sh`、systemd 看板单元；已同步到服务器 `~/Desktop/GeoFactorABCD`。

## P1 结果（negative pilot，务必如实引用）

A=18.8%、B=19.1%、C=20.9%、depth_box=15.4%、category_prior=12.2%（MAPE，n=8）。
H1/H2/H3 **在本数据上未获支持**。原因与定位见 `REVIEW/P1_abcd/INDEX.md`：
深度轴单侧不可辨识、初始化偏差被放大、C 无可修目标（未注入关联错误）、平面比例尺改用先验。

## 立即任务（按优先级）

1. **GPU smoke**：`bash deploy/setup_server.sh Qwen/Qwen3-VL-4B-Instruct` 后跑
   `python scripts/run_qwen_evidence.py --dataset data/dataset --out results/qwen_B --limit 4`
   与 `python scripts/run_d_line.py --dataset data/dataset --out results/D_line --limit 4`，
   记录真实 JSON 合法率、GPU 占用、耗时（日志在 `results/*/qwen_calls.jsonl`）。
2. **注入关联错误**：`build_dataset.py --swap-errors 1` 重建 test，验证 C 的 guard 接受率与尾部误差（H3 的可证伪形式）。
3. **真实数据**：ARKitScenes 3DOD 标注契约解析（`geofactor/data/arkitscenes.py` 尚未落地，见下）→ 公开 split。
4. **D 训练**：`build_d_sft.py` → `train_qwen_sft.py --steps 20`，与零样本对比 PCK@5。
5. 平面图尺度改由 Qwen 读数（`providers/plan_reader.py`）替代先验，报告读数误差。

## 未完成 / 明确标记

- `geofactor/data/arkitscenes.py`：仅有契约设计，未实现下载解析（数据量大、需 license 同意）。
- 真实照片精度：无独立尺量真值，**不得报告**。
- D 训练后模型、GRPO/rollout 训练：未执行。
- 正式 GPU 调度：需用户授权（服务器 GPU 当前被其他任务占用）。

## 边界

不泄漏 GT 到推理；不改原始照片；不覆盖旧 run；不虚构论文/实验；看板 localhost 只读；不向第三方上传房源。
