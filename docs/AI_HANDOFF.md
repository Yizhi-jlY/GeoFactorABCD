# AI_HANDOFF（2026-11-30 第二轮）

课题 GeoFactorABCD。工作流 v2.2；入口 README、AGENTS.md、docs/00–13。

## 当前状态 · lf2 GPU 验收

- Qwen3-VL-4B-Instruct 已在 lf2 的 3 号 RTX 4090 上以 BF16 运行，固定 revision 为 `ebb281ec70b05090aa6165b016eac8ec08e71b17`。环境、权重和数据位于 `~/local/geofactor`，完整运行目录为 `~/local/geofactor/runs/20261130-qwen3vl`。 [部署与复跑](../deploy/README.md)
- 共享 smoke 单图 1.66 秒，B 标签 9.69 秒，峰值分配显存 8.56 GiB。ABCD 的独立四场景 B 运行通过 3/4 场景完整标签校验，可配对尺寸 MAPE 从 20.997% 降至 19.992%。 [Smoke](../results/P1_qwen_lf2/smoke/report.json) · [B 结果](../results/P1_qwen_lf2/b/summary.json)
- D 的 9/9 次生成均可解析为 JSON，7/8 视角通过原图坐标契约。PCK@5 px 召回 0/15，0 因子通过像素验证。D→A 的逐景结果与去轮廓 A 相同。 [P1 记录](../REVIEW/P1_abcd/INDEX.md)
- 本地和 lf2 各通过 37 项 CPU 单测。真实照片评测、LoRA、原生 RGBA 模型与 GRPO 仍待执行。 [CPU 记录](../results/P1_qwen_lf2/env/cpu-audit.json)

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

1. **B/D 接续**。B 的漏标与过度排除、D 的越界和弃权均有逐场景日志。新的协议在验证集上确定后，再决定后续测试。 [实测记录](../REVIEW/P1_abcd/INDEX.md)
2. **注入关联错误**：`build_dataset.py --swap-errors 1` 重建 test，验证 C 的 guard 接受率与尾部误差（H3 的可证伪形式）。
3. **真实数据**：用现有 `geofactor/data/arkitscenes.py` 适配器准备 ARKitScenes 3DOD 公开 split。
4. **D 训练**：`build_d_sft.py` → `train_qwen_sft.py --steps 20`，与零样本对比 PCK@5。
5. 平面图尺度改由 Qwen 读数（`providers/plan_reader.py`）替代先验，报告读数误差。

## 未完成 / 明确标记

- `geofactor/data/arkitscenes.py` 已有适配器和契约测试，公开数据下载与正式评测待做。
- 真实照片精度：无独立尺量真值，**不得报告**。
- D 训练后模型、GRPO/rollout 训练：未执行。
- 正式 GPU 调度：需用户授权（服务器 GPU 当前被其他任务占用）。

## 边界

不泄漏 GT 到推理；不改原始照片；不覆盖旧 run；不虚构论文/实验；看板 localhost 只读；不向第三方上传房源。

---

# 第三轮接续（2026-11-30 晚，Agent 自主推进）

## 本轮完成（均有可复查证据）

1. **D 线补齐运行证据**：本仓 `results/P1_qwen_lf2/d/report.json` 复核完整
   （9/9 JSON、7/8 视角契约、PCK@5 召回 0/15、0 个有效像素因子、D→A 与去轮廓 A 逐景相同）。
   本地用正确格式数据集（ABC `build_dataset.py` 产物）复跑 `run_d_line.py --mock`：
   2 场景 / 4 视角契约全部通过、`d_factors=0`（`results/P1_d_mock_local/`）。
   此前用 `results/P0_D_dataset`（sketch SFT 的 list 型 manifest）调用会报
   `TypeError`，属**数据集格式不匹配**，不是 D 算法失败；正确调用方式已写入 `docs/07`。
2. **同步 ABC 的全部共享改进**：`feedback.py`（实例重关联）、`run.py`（`C-reassoc`）、
   `run_benchmark.py`（动作计数/逐轴可辨识）、`geofactor/data/cvbench.py`、
   `scripts/run_cvbench_eval.py` / `run_calibration.py` / `run_multistart.py`、
   `tests/test_reassoc.py` / `test_cvbench.py`、`configs/p1_cover.json`、
   `deploy/*`、`docs/BASELINE_REGISTRY.md`、`TASKS.md`、
   `REVIEW/S4_real_data/INDEX.md`。`sync_shared.py --check` 一致；**45 项单测全通过**。
3. **真实数据统一基准（Level-V）**：CV-Bench 首个零样本 Baseline 在 lf2 GPU 5 完成，
   20 题 accuracy **0.700**（随机 0.4225），结果在 ABC 仓
   `results/S4_cvbench/qwen3vl_4b/`；`REVIEW/S4_real_data/INDEX.md` 说明
   Level-M / Level-V 分层与 `target_size` 是像素面积（非米制真值）。
4. **状态纠正**：Qwen3-VL-4B 权重已完成落盘与 GPU 验收（此前"下载中"过期）；
   MapAnything/SceneAligner/G²VLM 三个 404 已核实为仓库名错误，官方仓库见
   `docs/BASELINE_REGISTRY.md`。
5. **交付**：`REVIEW/INDEX.md` 唯一入口（含 D 线专项）、`docs/07_实验矩阵.md`
   当前权威矩阵、`docs/AI_HANDOFF.md` 本段；看板 8766 = 200。

6. **C 线对照实验完成（部分修复、不显著）**：注入 1 处交换 n=8，
   C 60.14% → **C-reassoc 50.28%**（CI 30.28–72.80%）；无错误 val 接受率 0.0，
   等预算 11.88 vs 12.67 次动作/景；3 景改善、1 景恶化、2 景漏修、1 景选错视图，
   **H3 未获支持**。权威数值表在 ABC 仓 `REVIEW/C_feedback/INDEX.md`。

7. **cover v2 与 B conformal 校准完成**（ABC 仓产出，共享模块同源）：
   test 8 景 C-reassoc 14.70% 与 B 一致（无误修）；校准目标 90% → 实测
   94.55–98.21%（过度覆盖），弃权无 selective-risk 收益（均为负结果）。
   证据在 ABC `results/P1_calibration/`、`_bench_cover_v2/`。

## 未完成 / 阻塞（不得标为完成）
- Level-M 真实数据授权（ARKitScenes 3DOD / 3D-FRONT / Structured3D）。
- D 的 SFT / LoRA / GRPO 训练、真实照片评测、Qwen-Image 生成式路线（许可 `other`）。
- 其余约 185 GB 主干权重与外部 Baseline 权重/运行。
- **S6 正式实验与论文：未开始。**

## 数学/协议变化（需用户确认）

`C-reassoc` 取消 log-size 信赖域、改由独立 guard 损失门控；Level-M 与 Level-V 分层禁止混排。
D 专属 `geofactor/sketch/*` 与 `docs/10..13` 未改动。

## 验证命令

```bash
python -m unittest discover -s tests -v
python scripts/sync_shared.py --abc ../GeoFactorABC --check
python scripts/run_d_line.py --dataset <build_dataset.py 产物> --out <out> --mock --limit 2
```
