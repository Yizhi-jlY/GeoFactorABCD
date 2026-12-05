# REVIEW — V3 Qwen3-VL LoRA/GRPO P0

- **Task:** Continue from frozen V2.5 with a separate V3 LoRA/RL experiment using the installed Qwen3-VL-4B checkpoint.
- **State:** P0 v4 passed on Qwen3-VL-4B. The 30-step public-train pilot finished but failed the strict reward-diversity gate: 4 gradient updates, 10 correct saturated groups, 16 incorrect zero-variance groups. Its adapter is not promoted. A direct base-Qwen3-VL synthetic floorplan-image smoke passed, reading 4.80 m long-axis and 3.00 m short-axis labels.
- **V2.5:** untouched; remains the comparison baseline.
- **Scale behavior:** Qwen reads explicit unit-bearing dimensions and dimension lines directly from a floorplan image, maps them to room axes, classifies unique objects from cross-view photos, and directly elicits typical/plausible L/W/H ranges by subtype. The existing room solver calibrates plan anchors; a robust log-scale solver fits Qwen's uncertainty-bearing range priors to VGGT-relative edges. The public-dataset prior is an optional fallback/cross-check. V3 fuses room and Qwen range candidates by CI/reliability, lowers partial-wall/partial-object weights, and reports conflicts instead of forcing a single scale. One shared scale is then applied to every observed L/W/H edge. Numeric scales remain solver outputs, not Qwen-generated values.
- **Data boundary:** the pilot uses only public ARKit10 train split. Verified bundle contains 30 RGB frames from five train scenes. Built data contains 25 projected relation views, five furniture-prior scale tasks (four furniture-prior targets and one relative-only abstention), and five synthetic room-anchor tasks covering length-only, width-only, and both. No validation/test scenes, Office 235 photos/measurements, or sealed evaluator data entered training/reward.
- **Model:** `/home/jlyao/local/geofactor/models/Qwen3-VL-4B-Instruct-ebb281ec70b05090aa6165b016eac8ec08e71b17`, revision `ebb281ec70b05090aa6165b016eac8ec08e71b17`.
- **Stack:** Torch 2.15.0+cu132, Transformers 5.24.1, PEFT 0.22.0; TRL absent. P0 therefore uses a custom clipped group-relative sequence-mean log-probability smoke. This checks rollout/reward/LoRA gradients, not standards-compliant TRL GRPO or model accuracy.
- **One-time launch snapshot:** GPU 1 reported 33,223 MiB free of 49,140 MiB; admission requires 32,768 MiB and the launcher does not preempt other jobs. The worker rechecks free VRAM after acquiring the shared lock.
- **Run directory:** `/home/jlyao/local/geofactor/runs/officeblind_v3_qwen3vl_20261205/`; all run logs and outputs are retained. P0 v4 used `train_data_v5/` and `p0_grpo_smoke_v4/`. The 30-step pilot used `train_data_v6/` and `pilot_grpo_v1/`; its adapter remains a non-promoted experiment. The direct worker plan-image smoke is `qwen_floorplan_vision_smoke_v3/`.
- **Public image bundle SHA-256:** `8787d6f8c8d1bd75ae2c45add779f6fe38bd697b3c69759b91ee1db56218a6ff`.

## Next gate

All 16 LF2 unit/integration tests pass. The base Qwen3-VL direct plan-image smoke read 4.80 m and 3.00 m labels, directly elicited size intervals for desk/chair/cabinet, and selected the three synthetic objects for prior support. A prior-only synthetic solver smoke returned the constructed shared scale. The full synthetic Qwen→V2.1 room-anchor solver→shared-scale path passes. The pilot adapter remains unpromoted because reward variance was inadequate; retraining needs richer public train examples or an SFT warm start, followed by validation on a scene-disjoint public split. Do not use the adapter or claim accuracy gains until that gate passes. Freeze all V3 predictions before any independent sealed evaluation.

See [the full feasibility and protocol note](V3_lora_grpo_feasibility_20261204.md) and [the V3 protocol in source](../../docs/V3_LORA_GRPO_PROTOCOL.md).

The [V3 module validation report](V3_validation_results_20261205.md) records the 16 passing LF2 tests, direct Qwen size-range elicitation, and plan-image smoke.
