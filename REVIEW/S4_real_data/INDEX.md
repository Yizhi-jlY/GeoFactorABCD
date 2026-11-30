# S4 · 真实数据统一实验基准（2026-11-30）

本阶段只交付**可复查的数据契约、统一评测入口与真实状态**，不产出论文成绩。
结论先行：**Level-M（米制绝对尺寸）真实数据仍被授权阻塞；Level-V（VLM 空间推理）
统一契约已完成，CV-Bench 标注与图像 parquet 已落盘，评测待图像解包完成后执行。**

## 00 · 结论

0. **R3D-Bench GT 来源核实与纠错（2026-12-01）**：此前 `S5_r3d_gt/gt_size_audit.json`
   把 `meshes.metric_scale_*` 当成物体真实长宽高，**错误，已作废**。依据官方代码
   `facebookresearch/r3d` 与 parquet 实测确认：`metric_scale_*` 是 SAM3D **重建 mesh**
   的各向同性缩放（190/190 个 mesh 三轴完全相同），**不是 GT**；真实尺寸 GT 来自
   `gt_bboxes.obb_aabb`（`[xmin,xmax,ymin,ymax,zmin,zmax]`，米），已用
   global_how_long 226/226、how_much_longer_dim 226/226 交叉验证。容积 GT 来自
   ADT 真实 GLB 的 2mm 体素功能容积。R3D-Bench 为 evaluation-only，无训练 split。
   完整证据 `docs/papers/06_r3d_contract_verification.md`；审计产物已重生成
   （5532 实例 / 111 类，含 `correction_note`）。契约版本升至 `r3dbench-1.1`。
1. 建立两层基准并**禁止混排**：Level-M 用每轴相对误差 / MAPE（米）；Level-V 用
   multiple-choice accuracy。两者指标定义、数据域、真值类型都不同。
2. CV-Bench 是唯一已落盘的真实公开数据，属于 **Level-V**。它**没有米制绝对尺寸、
   相机位姿、深度图或实例掩膜**，不能替代 ARKitScenes / 3D-FRONT。
3. 此前登记的"CV-Bench 141 MB 已下载"不准确：那是未完成的 `.incomplete` 缓存。
   本轮已补下 `test_2d.parquet` 184.9 MB + `test_3d.parquet` 219.9 MB（共 405 MB），
   按 jsonl 的 `filename` 精确解包固定子集，并完成首个 Level-V 零样本评测：
   **20 题 accuracy 0.700**（随机基线 0.4225，19/20 答案解析成功，18.4 s）。
   样本量小，只是契约打通，不是论文成绩。
4. 数据集自带的 `build_img.py` 输出 `img/2D/000010.png`，与 jsonl 的
   `img/2D/count/ade20k_10.png` **不匹配**，直接运行会导致全部图像找不到。
   权威解包脚本为 `deploy/build_cvbench_images.py`（按 parquet 自带 `filename` 落盘并做 1:1 校验）。

## 02 · 契约与指标（唯一权威定义）

| 层 | 状态量 | 观测 | 指标 | 当前数据 |
|---|---|---|---|---|
| Level-M | `q=[cx,cy,cz,logL,logW,logH,yaw]`，尺寸 `exp(q[3:6])` 米 | RGB / mask / depth / 户型 / 相机先验 | 每轴 `\|pred-gt\|/gt`、MAPE、within-10%、可辨识轴 selective risk | 仅程序化合成集；真实授权阻塞 |
| Level-V | 多选题 `(A)..(F)` | 单图 + 问题 + 选项 | accuracy（未解析一律计错）、随机基线 `mean(1/n_choices)` | CV-Bench 2638 题 |

Level-V 的统一性由 `geofactor/data/cvbench.py`（契约版本 `cvbench-1.0`）保证：
固定分层子集（seed=42，每个 `(split, task)` 取相同题数）、统一 prompt 后缀、
统一答案解析 `parse_model_answer`、统一评分 `score`。所有 VLM baseline 必须走
`scripts/run_cvbench_eval.py` 这一个入口，不得各自解析答案。

**关于 `target_size`（本轮核实纠正）**：805/2638 条记录带 `target_size`，实测值是
像素面积/尺度（如 `283.0`），分布在 2D/Count(446) 与 2D/Relation(359)；其余为 `null`。
它是**像素标注，不是米制真值**。因此 `Item.has_metric_size_gt_m` 恒为 `False`，
`score()` 明确返回 `has_metric_size_gt_m=False` 与 `target_size_is_pixel_area=True`。
契约测试 `tests/test_cvbench.py` 覆盖该语义。

## 03 · 配置与版本

| 项 | 值 |
|---|---|
| 数据源 | `nyu-visionx/CV-Bench`，apache-2.0，HF |
| 标注文件 | `test_2d.jsonl` 820585 B、`test_3d.jsonl` 1069448 B（SHA-256 见 `dataset_audit.json`） |
| 图像 | `test_2d.parquet` 184906137 B、`test_3d.parquet` 219902227 B |
| 任务分布 | 2D/Count 788、2D/Relation 650、3D/Depth 600、3D/Distance 600 |
| 选项数分布 | 2 项 1850、4 项 493、5 项 156、6 项 139 |
| 子集协议 | `stratified_subset(items, per_task, seed=42)`，所有方法共享 |
| 评测配置 | `configs/p1_cover.json` 仅用于 Level-M；Level-V 用 `max_pixels=307200`、greedy |
| 契约版本 | `cvbench-1.0` |

## 05 · 输入输出（可检查样例）

- 输入样例：`results/S4_cvbench/contract_check/subset_manifest.json`（含每题完整字段、
  `target_size_px`、`has_metric_size_gt_m=false`、`bbox`）。
- 数据审计：`results/S4_cvbench/dataset_audit.json`（题数、分布、文件哈希、真值类型）。
- 阻塞记录：`results/S4_cvbench/contract_check/BLOCKED.json`（图像未解包时生成，
  逐条列出缺失原因，不静默跳过样本）。
- 解包校验：服务器 `/tmp/data/CV-Bench/extract_manifest.json`（parquet 哈希、写入数、
  与 jsonl 的 1:1 覆盖校验）。
- 输出（**已执行**）：`results/S4_cvbench/qwen3vl_4b/report.json`（总体/分层 accuracy
  + 逐题响应）、`table.md`、`qwen_calls.jsonl`（每次调用的原始响应与耗时）。
  该目录由 lf2 运行后拉回本地，与服务器 `~/Desktop/GeoFactorABC/results/S4_cvbench/qwen3vl_4b/` 同源。

## 06 · 结果（如实，不填充未运行项）

| 项 | 状态 | 证据 |
|---|---|---|
| 数据审计 | **完成** | `dataset_audit.json` |
| 统一契约 + 5 项契约测试 | **完成** | `tests/test_cvbench.py`（ABC 38 项 / ABCD 45 项全通过） |
| 标注 jsonl 落盘 | **完成** | 2638 题，两个文件 SHA-256 已记录 |
| 图像 parquet 落盘 | **完成** | 405 MB，tmux `dl_cvbench` 日志 `CVBENCH_PARQUET_DONE` |
| 固定 20 题子集图像解包 | **完成** | 子集脚本 `SUBSET_EXTRACT_DONE written 19 skipped 1`，`missing []` |
| 全量图像解包 | **完成** | 全量 2638 张已落盘 `lf2:/tmp/data/CV-Bench/img` |
| Level-V Qwen3-VL-4B 零样本评测（20 题契约小样本） | **完成** | `results/S4_cvbench/qwen3vl_4b/report.json`：20 题 accuracy 0.700，随机 0.4225 |
| **Level-V Qwen3-VL-4B 零样本评测（全量 2638 题）** | **完成（2026-12-01）** | `results/S4_cvbench/qwen3vl_4b_full/{report.json,table.md,qwen_calls.jsonl}`：accuracy **0.8241**、随机 0.4180，2555/2638 解析成功；2D/Count 0.6891、2D/Relation 0.8292、3D/Depth 0.9417、3D/Distance 0.8783；lf2 RTX4090，2749.5 s。**Level-V，不进入 MAPE 主表，不代表外部论文复现** |
| Level-M 真实数据（ARKitScenes 3DOD / 3D-FRONT） | **阻塞** | Apple 条款同意 / 申请表单；适配器 `geofactor/data/arkitscenes.py` 已单测 |

## 07 · 证据路径与命令

```bash
# 数据（lf2）
bash deploy/download_cvbench.sh                 # 续传 parquet
python deploy/build_cvbench_images.py           # 精确解包（服务器 /tmp 同名脚本）

# 契约检查（无模型，永不报告为结果）
python scripts/run_cvbench_eval.py --data-root <root> --out <dir> --mock --per-task 4

# Level-V 统一评测（Qwen 零样本）
python scripts/run_cvbench_eval.py --data-root /tmp/data/CV-Bench --out <dir> \
    --model <local-Qwen3-VL-4B-path> --per-task 5 --max-pixels 307200
```

复跑边界：Level-V accuracy 只描述 VLM 在该 VQA 子集上的表现，**不是**三维度量
重建精度；不得写进 A/B/C/D 的 MAPE 主表，也不得据此宣称任何外部论文的复现成功。

## 01 · 需要用户判断

1. ARKitScenes 3DOD 条款同意、3D-FRONT/FUTURE、Structured3D 申请（Level-M 唯一前置）。
2. 是否允许在 lf2 的空闲 GPU 上跑 Level-V 子集与后续 185 GB 主干权重队列。
3. 是否把 VSI-Bench（`nyu-visionx/VSI-Bench`）、MindCube（`MLL-Lab/MindCube`）纳入 Level-V 队列。
