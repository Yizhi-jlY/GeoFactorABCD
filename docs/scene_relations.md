# Scene Relations and Interaction Reasoning

This optional V2.5 layer models object-to-object and object-to-room relations as
evidence. It reads frozen predictions, instance associations, the room frame,
and scale route. It does not mutate the V2.5 base run.

## Relation evidence

`code/scene_relations.py` builds candidate relations for every object in a room:

- **Occlusion:** 2D object-box overlap plus camera-space depth order. A
  multi-view candidate needs the same front/behind order in at least two views.
  SAM mask-boundary contact is retained as a separate signal, so disjoint masks
  do not erase box/depth evidence.
- **Contact and stacking:** existing V2.5 spatial-contact records are retained;
  observed 3D box gaps are compared with reported extent uncertainty to produce
  low-level contact, adjacency, above, and rests-on candidates.
- **Support-aware dimension completion:** an explicitly confirmed support
  relation can extend an object's observed vertical extent to the support plane.
  It can refer to `room_floor` or the top of another object. Optional occluder
  evidence decomposes the height into non-overlapping segments.
- Every inferred relation is marked as a candidate. Observed surface boxes may
  be incomplete and are not treated as full physical volumes.
- `dimension_completeness.json` lists L/W/H completeness status for every
  physical object. Multi-view occlusion flags review-required axes; contact,
  stacking and support evidence are linked by relation ID. The status remains
  “not established” unless a separate support-aware completion candidate exists.

The relation graph is useful across all object pairs. The high bookcase B / sofa
case is one example: it is found in three shared views by box overlap and depth
order even though the SAM masks do not touch.

## Qualitative support configuration

Copy `config/scene_relations_template.json` and add one entry per confirmed
support relation. `support_surface` accepts `room_floor` or `object_top`; the
latter also requires `support_object_id`. `occluder_object_id` is optional and
requires a multi-view occlusion candidate. A configured relation can only create
a separate dimension candidate; it cannot overwrite the base prediction.

## Qwen review plus physical optimization

Each run writes `scene_relation_reasoner_request.json` with object IDs, observed
geometry, views, candidate relations, unit conventions, and a JSON response
contract. `code/model_workers/scene_relation_qwen_worker.py` asks the local
Qwen3-VL model to review each image with the existing object boxes overlaid. It
returns qualitative relations, hidden-part/visibility evidence, and separate
2D missed-instance proposals. It does not return object dimensions, world
coordinates, or yaw values. The worker uses the local model and the shared GPU
lock; it requires the configured free-VRAM threshold before loading weights.

`code/scene_relation_reasoner.py` validates object/view/evidence IDs and rejects
Qwen responses that contain numeric pose or dimension corrections. Repeated
relations must be supported by multiple views and independent source groups
before they enter the geometry solve. The model's confidence is retained as
metadata, not treated as a calibrated probability.

`code/scene_physics_optimizer.py` computes numerical candidates with a robust
least-squares objective over centers and yaw. It uses V2.5 pose/box estimates as
priors and relation factors for support/resting contact, touching/adjacency,
parallel/perpendicular orientation, vertical order, and camera-space occlusion
order. In compact form, the solve minimizes robust prior residuals
`rho(||c-c0||/sigma_c, wrap_pi(yaw-yaw0)/sigma_yaw)` plus support, contact,
orientation and camera-depth residuals. Dimensions remain fixed except when a
confirmed support surface exposes a missing vertical segment. A support
completion extends the box to the plane and moves its center so the observed top
stays fixed. Translation and rotation use explicit trust-region limits.
Held-out source groups provide a relation guard; without independent guard
evidence, the result remains an unpromoted candidate.

Qwen's missed-instance proposals remain 2D proposals until SAM3 produces a mask
and the V2.5 geometry/instance-association path assigns a consistent 3D object.
The worker never inserts a one-view proposal directly into the frozen 3D scene.
`code/promote_missed_instance_candidates.py` implements this isolated path: it
copies per-view Qwen/SAM inputs, generates SAM3 masks only for affected views,
reuses cached VGGT world points, reruns instance association, and appends only
new object IDs whose observation IDs do not overlap the frozen objects. New
single-view objects stay marked low-confidence candidates.

If model generations completed and were logged but a later response-aggregation
step failed, `code/recover_qwen_relations_from_log.py` can reconstruct the
structured response from the saved per-view Qwen log without loading or calling
the model again. It creates a new response freeze and leaves the failed attempt
log intact.

After any new physics candidate freeze, `code/prepare_candidate_evaluator_input.py`
packages its prediction-only CSV/JSON files into a separate standard V2.5 freeze.
Only then may the independent evaluator be run with its sealed root. The helper
never opens sealed data; evaluation output stays separate from inference inputs.

Run the end-to-end relation layer on an existing frozen V2.5 run:

```powershell
python code/run_scene_interaction_pipeline.py `
  --run-root <frozen-v2.5-run> `
  --project-root <room-artifact-root> `
  --relation-config <qualitative-relations.json> `
  --physics-config config/scene_physics_optimizer.json `
  --out <new-output-directory> `
  --run-qwen
```

To include 3D reconstruction proposals for missed 2D items, also supply
`--run-object-recall --recall-assets-root <base-inference-run> `
`--recall-scale-estimate <scale-estimate.json>`. `--sam-python` can point to the
SAM3 environment; `--sam-wait-hours` can queue the isolated candidate stage under
the shared GPU admission policy.

The optimizer records its config and relation guard losses. It does not use
office furniture measurements to set limits. Both Qwen and geometry outputs
remain in separate frozen artifacts; neither writes the V2.5 base predictions.

## Running the relation layer

```powershell
python code/scene_relations.py `
  --run-root <frozen-v2.5-run> `
  --project-root <room-artifact-root> `
  --relation-config <qualitative-relations.json> `
  --out <new-output-directory>
```

The output directory must be new. It contains the relation graph, dimension
completion candidates, per-object/per-axis completeness audit, Qwen request
JSON, candidate-only Viewer, and a separate SHA-256 freeze manifest.

To run it as an optional step after the normal V2.5 metric workflow, supply
`--scene-relations-config <qualitative-relations.json>`. The base V2.5 prediction
is frozen first; relation-derived artifacts are written as a separate child
directory afterward.

The next experimental track is **V3 LoRA-GRPO**; its training/data gates and
reward design are documented in [V3_LORA_GRPO_PROTOCOL.md](V3_LORA_GRPO_PROTOCOL.md).
