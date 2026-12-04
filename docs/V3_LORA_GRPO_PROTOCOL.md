# GeoFactor OfficeBlind V3: LoRA + GRPO Protocol

**Status: Qwen3-VL P0 passed; a 30-step public-train pilot is running in an isolated LF2 tmux session.** The trainer enforces
the shared GPU lock and waits for one GPU with at least 32 GiB free. V3 is a
separate experimental line. It keeps the V2.5 base checkpoint, predictions and
viewers immutable.

## Model role

The Qwen3-VL policy proposes evidence-backed scene relations, visibility labels and
possible missed 2D instances. It does not emit metric dimensions or free-form 3D
coordinates. A deterministic, robust geometry optimizer converts validated
relations into candidate centers, yaw angles and cuboid extents.

For metric scale V3 will expose two explicit modes:

- **Room-anchor mode:** when the input contains explicit length/width labels or the user supplies one or both room dimensions, candidate values and axis metadata feed the existing room solver. Qwen can select/map the supplied anchor IDs; the geometry solver estimates metres per VGGT unit from each supplied anchor, with length-only, width-only and both routes kept separate. The current V3 worker consumes already-extracted anchor candidates; raw floorplan OCR, dimension-line detection and plan-to-room registration are not yet implemented in this branch. Area-only plans or uncertain line matches do not identify a unique scale.
- **Furniture-prior mode:** with no room dimension, Qwen identifies furniture subtype and visibility only. A prior library built from public training splits supplies category/subtype L/W/H distributions; a robust log-scale solver estimates an approximate scale and uncertainty. Each `physical_object_id` contributes once, horizontal L/W may swap, and H remains vertical. Qwen must not invent a furniture size. Without enough informative objects, V3 reports relative-only or abstains.

The two modes are evaluated separately before any reliability-weighted fusion. The furniture-prior result is explicitly `estimated/approximate`; it is not a measured scale. Qwen3-VL selects evidence and source; the physical solver returns numeric `m/VGGT unit` and object dimensions.

The experiment separates five effects: V2.5 base; Qwen3-VL zero-shot + physics;
LoRA-SFT + physics; LoRA-GRPO + physics; and deterministic physics without Qwen.
This prevents attributing geometry-solver gains to the language-model adapter.

The integrated inference path can ask the same local Qwen worker for a separate,
non-numeric scale-evidence JSON (`--scale-evidence-request`). It validates IDs
against the provided room anchors or unique object list, freezes that evidence,
then `run_metric_scale.py` applies the existing room-anchor solver or the public
furniture-prior solver after the physics candidate is written. The resulting
per-object metric dimensions and axis segments are frozen in a separate output
folder. The request template is `config/v3_scale_evidence_request_template.json`.

## Training sequence

1. **Model gate:** use the installed Qwen3-VL-4B-Instruct checkpoint (revision
   `ebb281ec70b05090aa6165b016eac8ec08e71b17`) and record
   its verified revision, processor/chat template,
   license, architecture, Python/Torch/Transformers/PEFT/TRL versions and actual
   LoRA target modules. Run a one-sample image/JSON contract plus one-batch
   forward/backward and measure peak VRAM/step time.
2. **SFT LoRA baseline:** train relation, visibility and detection-proposal
   outputs on public training scenes. Keep the frozen geometry optimizer fixed.
3. **GRPO LoRA:** sample K structured candidates; score only train split labels
   and deterministic geometry outcomes. Use separate source-group fit and guard
   evidence. Reject IDs or evidence not present in the input contract.
4. **Freeze:** save adapter, model revision, data manifest, prompts, reward
   weights, rollout traces, environment and SHA-256 before test/evaluator access.
5. **Evaluation:** compare all five baselines on scene-disjoint public test
   scenes, then run Office 235 only after the V3 output freeze and use its sealed
   evaluator once. No post-test tuning.

## Reward design

Use a transparent weighted reward with components for JSON/ID validity, relation
precision/recall, visibility/hidden-part labels, object-recall precision, fit
geometry improvement, source-disjoint guard improvement, calibrated abstention,
hallucination penalties and inference cost. An invalid relation or invented
object ID receives a hard penalty. A lower fit residual alone is insufficient:
the held-out guard must also improve. Office furniture measurements and sealed
Ground Truth are forbidden in prompts, training rewards and parameter selection.

## Data and metrics

Split public data by scene/house/CAD family before generating augmentations.
Public training labels may supervise training reward; validation selects
hyperparameters; test is frozen. Keep Office 235 as a held-out inference and
post-freeze evaluation case.
The currently staged ARKit10 subset has only five train scenes and 30 views; the
public-train pilot has 25 projected relation views, five furniture-prior scale
rows (four prior-supported candidates and one correct relative-only abstention),
and five synthetic room-anchor rows covering length-only, width-only, and both.
It is sufficient for a small RL pilot, not a broad accuracy claim. P0 v4
completed with one nonzero-gradient relation update; the furniture-prior and
room-anchor groups were unanimously correct and had saturated rewards. Peak P0
VRAM was 12.493 GiB. No Office 235 adapter accuracy evaluation has run.

Report object precision/recall, cross-view IDF1, relation F1, 3D box IoU, center
error, yaw MAE, per-axis dimension MAE/MAPE, guard residual, calibration/risk
coverage, abstention and runtime/memory. Use multiple training seeds and
scene-bootstrap intervals. Claim V3 improves accuracy only if GRPO+physics
repeats gains over both SFT+physics and deterministic physics without degrading
object precision, calibration or guard performance.

## Compatibility caveat

LoRA is parameter-efficient, but it does not guarantee an accuracy gain and
does not remove the activation/rollout cost of VLM reinforcement learning.
The current TRL GRPO documentation includes a Qwen3-VL 2B example; the deployed
4B checkpoint and local Transformers/PEFT stack still require the P0 multimodal
forward/backward and rollout check. The server venv does not yet have TRL, so
P0 uses a custom clipped group-relative policy-gradient implementation with a
sequence-mean log-probability ratio over the existing Transformers/PEFT stack.
This is a compatibility smoke, not a standards-compliant TRL GRPO result. If processor, target modules or reward rollout fail,
stop at P0 and correct the model-specific adapter before longer training.

The passed P0 output is `p0_grpo_smoke_v4/`. The current 30-step pilot runs in
tmux session `officeblind-v3-qwen3vl-pilot-20261205`. Logs and outputs are
isolated under `/home/jlyao/local/geofactor/runs/officeblind_v3_qwen3vl_20261205/`.
The input image ZIP SHA-256 is recorded in the accompanying REVIEW manifest.

References: [Qwen3-VL-4B model card](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct),
[TRL GRPO trainer](https://huggingface.co/docs/trl/grpo_trainer),
[TRL PEFT integration](https://huggingface.co/docs/trl/peft_integration),
[LoRA](https://arxiv.org/abs/2106.09685),
[GRPO / DeepSeekMath](https://arxiv.org/abs/2402.03300).
