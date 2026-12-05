# GeoFactor OfficeBlind V3: LoRA + GRPO Protocol

**Status: Qwen3-VL P0 passed; the 30-step public-train pilot failed the reward-diversity gate; direct plan-image Qwen smoke passed.** V3 remains a
separate experimental line. It keeps the V2.5 base checkpoint, predictions and
viewers immutable.

## Model role

The Qwen3-VL policy proposes evidence-backed scene relations, visibility labels,
possible missed 2D instances, and reads explicitly printed room dimensions from
a supplied plan. It does not invent furniture dimensions, a VGGT scale, or
free-form 3D coordinates. A deterministic, robust geometry optimizer converts
validated relations into candidate centers, yaw angles and cuboid extents.

For metric scale V3 will expose two explicit modes:

- **Room-anchor mode:** Qwen-VL can inspect the supplied floorplan image directly and read explicit linear dimension labels, map their dimension lines to long/short room axes, and report OCR confidence/evidence. The deterministic V2.1 room-wall solver then checks those candidate dimensions against the VGGT room geometry. User-entered length-only, width-only and both routes remain separately identified. Area-only plans or uncertain labels do not identify a unique scale.
- **Furniture-prior mode:** with no room dimension, Qwen identifies each unique object's subtype/visibility and directly elicits a typical and plausible L/W/H range from its general learned knowledge. The ranges are tagged as approximate, non-empirical priors with confidence; an optional public-train prior library can serve as a fallback/cross-check. A robust log-scale solver fits the range distributions to VGGT-relative extents. Each `physical_object_id` contributes once, horizontal L/W may swap, and H remains vertical. Qwen does not output the final VGGT scale or one exact object's measured dimensions. Without enough informative objects, V3 reports relative-only or abstains.

The two modes are evaluated separately before any reliability-weighted fusion. The furniture-prior result is explicitly `estimated/approximate`; it is not a measured scale. Qwen3-VL selects evidence and source; the physical solver returns numeric `m/VGGT unit` and object dimensions.

The experiment separates five effects: V2.5 base; Qwen3-VL zero-shot + physics;
LoRA-SFT + physics; LoRA-GRPO + physics; and deterministic physics without Qwen.
This prevents attributing geometry-solver gains to the language-model adapter.

The integrated inference path builds a scale-evidence request from unique V2.1/V2.5 object IDs, relative L/W/H, optional user-configured room values and an optional floorplan image. Qwen-VL reads the plan image directly, extracts explicit unit-bearing dimension labels and maps each dimension line to the long/short room axis; the code accepts a single dimension object or a list but rejects unsupported units, area-only values and low-confidence labels. The same loaded Qwen session uses its per-view photos to classify object subtypes and visibility, then directly elicits typical/plausible furniture size ranges. `run_metric_scale.py` fills a private room-anchor config, invokes the existing wall/room solver, converts Qwen's ranges to uncertainty-bearing log priors and fits those to VGGT-relative edges. It fuses room and furniture candidates by CI/reliability. Material disagreement produces a conflict diagnosis and no scale. Per-object metric dimensions, line segments, candidate sources and a SHA-256 freeze are written to a new output directory.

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
pilot has 25 projected relation views, five furniture-prior rows (four
prior-supported targets and one relative-only abstention), and five synthetic
room-anchor rows covering length-only, width-only and both. P0 v4 passed with
one nonzero-gradient relation update and two correct saturated groups (peak
VRAM 12.493 GiB). The subsequent 30-step pilot ended incomplete: 4 updates, 10
correct saturated groups and 16 zero-variance groups that were not correct. Its
adapter is not promoted or claimed to improve accuracy. No Office 235 adapter
accuracy evaluation has run.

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

The passed P0 output is `p0_grpo_smoke_v4/`; the failed-gate pilot output is
`pilot_grpo_v1/`. Logs and outputs are isolated under
`/home/jlyao/local/geofactor/runs/officeblind_v3_qwen3vl_20261205/`. A direct
Qwen3-VL floorplan vision smoke on a synthetic plan read the two explicit labels
as 4.80 m (long axis) and 3.00 m (short axis); it used the base checkpoint, not
the incomplete pilot adapter. The 12 unit/integration tests pass on LF2; no
Office images or sealed measurements were used.

References: [Qwen3-VL-4B model card](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct),
[TRL GRPO trainer](https://huggingface.co/docs/trl/grpo_trainer),
[TRL PEFT integration](https://huggingface.co/docs/trl/peft_integration),
[LoRA](https://arxiv.org/abs/2106.09685),
[GRPO / DeepSeekMath](https://arxiv.org/abs/2402.03300).
