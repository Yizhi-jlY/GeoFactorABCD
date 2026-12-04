# REVIEW — V3 Qwen3-VL LoRA/GRPO P0

- **Task:** Continue from frozen V2.5 with a separate V3 LoRA/RL experiment using the installed Qwen3-VL-4B checkpoint.
- **State:** P0 v4 passed on Qwen3-VL-4B. Its relation group produced one nonzero-gradient update; prior and room-anchor groups were unanimously correct with saturated rewards. Peak P0 VRAM was 12.493 GiB. A separate 30-step public-train pilot is now running in tmux `officeblind-v3-qwen3vl-pilot-20261205` with its own output path.
- **V2.5:** untouched; remains the comparison baseline.
- **Scale behavior:** supplied room length, width, or both are handled by the deterministic room-anchor solver, with each input route reported separately. Without a room anchor, Qwen selects visible/partially visible, distinct furniture IDs; the public-train prior solver weights partial objects lower and estimates approximate metres/VGGT-unit with uncertainty or abstains. Qwen is not allowed to invent numerical dimensions or scale. Raw plan OCR/dimension-line extraction is still an upstream gap; V3 currently consumes explicit config values or pre-extracted anchor candidates.
- **Data boundary:** the pilot uses only public ARKit10 train split. Verified bundle contains 30 RGB frames from five train scenes. Built data contains 25 projected relation views, five furniture-prior scale tasks (four furniture-prior targets and one relative-only abstention), and five synthetic room-anchor tasks covering length-only, width-only, and both. No validation/test scenes, Office 235 photos/measurements, or sealed evaluator data entered training/reward.
- **Model:** `/home/jlyao/local/geofactor/models/Qwen3-VL-4B-Instruct-ebb281ec70b05090aa6165b016eac8ec08e71b17`, revision `ebb281ec70b05090aa6165b016eac8ec08e71b17`.
- **Stack:** Torch 2.15.0+cu132, Transformers 5.24.1, PEFT 0.22.0; TRL absent. P0 therefore uses a custom clipped group-relative sequence-mean log-probability smoke. This checks rollout/reward/LoRA gradients, not standards-compliant TRL GRPO or model accuracy.
- **One-time launch snapshot:** GPU 1 reported 33,223 MiB free of 49,140 MiB; admission requires 32,768 MiB and the launcher does not preempt other jobs. The worker rechecks free VRAM after acquiring the shared lock.
- **Run directory:** `/home/jlyao/local/geofactor/runs/officeblind_v3_qwen3vl_20261205/`; all prior run logs are retained. P0 v4 used `train_data_v5/` and `p0_grpo_smoke_v4/`. The 30-step public-train pilot uses `train_data_v6/` and `pilot_grpo_v1/`, with log `pilot_grpo_v1.log` and exit code file `pilot_grpo_v1.exitcode`.
- **Public image bundle SHA-256:** `8787d6f8c8d1bd75ae2c45add779f6fe38bd697b3c69759b91ee1db56218a6ff`.

## Next gate

P0 v4 has passed. Read the 30-step pilot manifest when it finishes and distinguish train reward/gradient behavior from accuracy. Even if the pilot completes, five scenes are not enough to claim generalization. Freeze the adapter and V3 predictions before any independent sealed evaluation.

See [the full feasibility and protocol note](V3_lora_grpo_feasibility_20261204.md) and [the V3 protocol in source](../../docs/V3_LORA_GRPO_PROTOCOL.md).
