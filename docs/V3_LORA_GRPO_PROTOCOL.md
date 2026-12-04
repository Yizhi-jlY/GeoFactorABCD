# GeoFactor OfficeBlind V3: LoRA + GRPO Protocol

**Status: proposed; no training run has been authorized or started.** V3 is a
separate experimental line. It keeps the V2.5 base checkpoint, predictions and
viewers immutable.

## Model role

The Qwen policy proposes evidence-backed scene relations, visibility labels and
possible missed 2D instances. It does not emit metric dimensions or free-form 3D
coordinates. A deterministic, robust geometry optimizer converts validated
relations into candidate centers, yaw angles and cuboid extents.

The experiment separates five effects: V2.5 base; Qwen zero-shot + physics;
LoRA-SFT + physics; LoRA-GRPO + physics; and deterministic physics without Qwen.
This prevents attributing geometry-solver gains to the language-model adapter.

## Training sequence

1. **Model gate:** record exact checkpoint ID/revision, processor/chat template,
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

Report object precision/recall, cross-view IDF1, relation F1, 3D box IoU, center
error, yaw MAE, per-axis dimension MAE/MAPE, guard residual, calibration/risk
coverage, abstention and runtime/memory. Use multiple training seeds and
scene-bootstrap intervals. Claim V3 improves accuracy only if GRPO+physics
repeats gains over both SFT+physics and deterministic physics without degrading
object precision, calibration or guard performance.

## Compatibility caveat

LoRA is parameter-efficient, but it does not guarantee an accuracy gain and
does not remove the activation/rollout cost of VLM reinforcement learning.
TRL's current GRPO VLM compatibility list must be checked against the exact
Qwen3.5 checkpoint. If its model class, multimodal processor, chat template or
LoRA target modules are not explicitly supported, stop after the compatibility
smoke and implement a model-specific adapter before any formal training.

References: [Qwen3.5 model card](https://huggingface.co/Qwen/Qwen3.5-4B),
[TRL GRPO trainer](https://huggingface.co/docs/trl/grpo_trainer),
[TRL PEFT integration](https://huggingface.co/docs/trl/peft_integration),
[LoRA](https://arxiv.org/abs/2106.09685),
[GRPO / DeepSeekMath](https://arxiv.org/abs/2402.03300).
