# 需用户亲自授权的数据：官方入口与操作清单（2026-12-01 核实）

> 只有以下 5 项需要你本人操作。其余公开数据（R3D-Bench、CV-Bench、MindCube、
> PointArena 等）我已在自动下载，不需要你介入。**授权链接/JSON 不要提交到任何公开仓库**，
> 下载后放 lf2 本地路径即可。每项给出确切入口、你要做的事、预期文件、以及拿到后我做什么。

---

## 1. Aria Digital Twin（ADT）—— R3D-Bench 的 RGB-D 帧与 3D 物体模型

**为什么要它**：已下载的 R3D-Bench 只有 QA/GT，不含 RGB 帧。完整 VLM 工具推理、
三维重建 baseline 复现都需要 ADT 的 RGB-D 序列；家具真实尺寸的功能容积来自 ADT 物体 mesh。
官方 R3D-Bench 就是建在 ADT 的 57 个序列上。

- **官方入口**：https://www.projectaria.com/datasets/adt/ （点 “Download Dataset”，
  需同意 Meta/Project Aria 条款，可能需要登录 Meta 账号）。
- **你要做**：
  1. 在该页接受条款并申请下载；
  2. 你会收到一个**个人 CDN 文件**（JSON，内含限时下载 URL），把它存到 lf2 本地，
     例如 `/tmp/data/adt/your_ADT_download_urls.json`；把本地路径告诉我，**不要把 JSON 内容贴出来或入库**。
- **预期文件**：按 R3D 官方 `sequences.txt`（57 个序列名），用
  `aria_dataset_downloader --cdn_file <JSON> --output_folder $ADT_ROOT --data_types 0 1 2 3 4 5 6 7 8 9 --sequence_names $(cat sequences.txt)` 下载。
  每序列 6–7 GB（全 57 个约 370 GB）。另需 ADT object library（`{name}/3d-asset.glb`，
  同页面 “Publicly Available 3D Object Models”）。
- **拿到后我做**：先用 **1→3→10 个序列**跑通（不盲目下 370 GB），提取 3 FPS/512×512 帧
  （官方 `populate_frames`），接入我写的 R3D loader，跑 Qwen 直预测 baseline 与 A/AB/ABC/ABCD 端到端，
  严格做到预测初始化与 GT 分离。
- **优先级**：★★★★★（Level-M 真实度量唯一最直接的入口）。

## 2. ARKitScenes 3DOD —— ✅ 已解决，无需你操作

**更新（2026-12-01）**：本地实测官方 `download_data.py` **无需登录凭证**即可下载。
已自动下载 2 个真实场景（`40753679`/`40753686`，RGB+depth+内参+位姿+3dod JSON+mesh，228 MB），
并完成真实 GT 尺寸审计（`results/S6_arkit_real/`，见 `docs/papers/07_arkitscenes_contract_verification.md`）。
**此项从"需授权"清单移除**，我会按 1→10→50–100 场景继续自动扩展。

- 官方入口（备查）：https://github.com/apple/ARKitScenes（`download_data.py 3dod --video_id <id>`）；
  完整 3dod 623.4 GB，按 video_id 渐进，无需全量。
- 预期文件：`{video_id}_frames/{lowres_wide, lowres_depth, lowres_wide_intrinsics}` +
  `{video_id}.traj` + `{video_id}_3dod_annotation.json` + `{video_id}_3dod_mesh.ply`。
- 后续我做：Qwen 直预测 + A/AB/ABC/ABCD 端到端 + 外部几何 baseline；逐家具长宽高/厘米误差/
  覆盖率/失败案例；原图+预测分割+关键点+3D 框+户型约束可视化。GT 严格不用于预测初始化。

## 3. 3D-FRONT / 3D-FUTURE —— 户型布局与家具尺寸

**为什么要它**：户型约束与带精确尺寸的家具模型，直接支撑 A 线的"户型约束"和尺寸先验。

- **官方入口（重要变化）**：原分发页 `https://tianchi.aliyun.com/specials/promotion/alibaba-3d-scene-dataset`
  **现已返回 404，官方联系邮箱无人回复**（2026-12-01 核实）。仍需走 Alibaba 的 3D-FRONT Terms of Use
  （CC BY-SA-NC 4.0，仅研究）。
- **你要做（二选一）**：
  1. **官方渠道**：尝试从上述天池页或 Alibaba 联系渠道获取 Terms of Use PDF 并邮件申请
     （历史做法：发邮件至 `3dfront@list.alibaba-inc.com`，附签署的 ToU），通常 3–5 个工作日；
  2. **可用的 gated 镜像（推荐先试）**：HF `Spatial1ntelligence/3d-front-indoor-renders`
     （https://huggingface.co/datasets/Spatial1ntelligence/3d-front-indoor-renders），
     需填写 Name/Affiliation/研究用途并勾选接受 3D-FRONT 条款；含 20,240 张渲染图 +
     深度（mm）+ 实例分割 + 每物体 6DoF 位姿/尺寸/bbox + 相机内参，约 15.1 GB，可按房间单取。
- **预期文件**：`3D-FRONT/`（房间布局 json）、`3D-FUTURE-model/`（家具 glb + `model_info.json`）、
  `3D-FRONT-texture/`；或镜像的 `renders/*.tar`（每房间 `rgb.png/depth.png/instance.png/json`）。
- **拿到后我做**：接入户型约束与家具尺寸先验；与 ARKitScenes 形成"真实扫描 vs 合成布局"对照。
- **优先级**：★★★☆☆（官方渠道不确定，镜像可先试）。

## 4. Structured3D —— 户型图/布局/家具 bbox（ECCV'20）

**为什么要它**：含 3.5K 户型的精确 2D/3D 结构标注、家具 bbox、渲染 RGB，带官方 train/val/test 划分，
是户型约束与尺寸标注的高质量来源。

- **官方入口**：https://github.com/bertjiazheng/Structured3D
- **你要做**：
  1. 填同意表单 https://forms.gle/LXg4bcjC2aEjrL9o8 ；
  2. 接受 Terms of Use（Google Drive 链接在仓库 README）；
  3. 等待作者发下载权限（代码 MIT，数据受 ToU 约束）。
- **预期文件**：每 `scene_xxxxx` 下有渲染图、深度、法线、语义、布局（json）、
  家具 3D bbox 标注；官方划分 train `scene_00000-02999` / val `03000-03249` / test `03250-03499`。
- **拿到后我做**：用官方划分做独立评测；接入户型图约束与家具尺寸 GT。
- **优先级**：★★★☆☆。

## 5. Qwen3.5-4B 权重下载的最后分片（无需授权，但受带宽所限）

- 状态：已下 12/14 文件，最后 `model.safetensors-00002-of-00002.safetensors` 超时后正在自动续传
  （tmux `dl_qwen35`）。这是**自动化任务，不需要你操作**，列出仅为说明它不是阻塞项。
- 如果遇到多次超时，我会改用单线程 + 更长超时重试，不需要你介入。

---

## 我不需要你做的事（正在进行，无需等待）

- R3D-Bench 标注（已完成）、CV-Bench 全量评测（运行中）、MindCube（已完成）、
  PointArena（下载中）、Qwen3-VL-4B（已就绪）、公开数据队列（后台续传）。
- 所有代码实现、论文精读、baseline 复现、失败分析、看板与登记维护。

## 隐私与安全承诺

- 你的 CDN JSON / 授权链接只放 lf2 本地，**不进 git、不上传第三方、不写入公开仓库**。
- 本地房源图片只做只读扫描，原图不改、不外传。
