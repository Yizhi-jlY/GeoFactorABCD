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

## Optional Qwen interface

Each run writes `scene_relation_reasoner_request.json` with object IDs, observed
geometry, views, candidate relations, unit conventions, and a JSON response
contract. No model is called by this step. A Qwen/VLM provider can consume that
request and produce relation and pose-correction proposals.

`code/scene_relation_reasoner.py` validates those proposals against known object
IDs, view observation IDs, and relation IDs. `make_candidate` combines repeated
pose proposals by confidence-weighted medians, caps translation and yaw deltas
using explicit CLI limits, and writes candidate centers and orientations into a
separate copy. It never writes metric measurements or changes the frozen input.

Example after a model provider has created `qwen_response.json`:

```powershell
python code/scene_relation_reasoner.py `
  --request <run>/scene_relation_reasoner_request.json `
  --response qwen_response.json `
  --base-prediction <run>/predictions_v2_5.json `
  --base-freeze <run>/FINAL_PREDICTIONS_FROZEN.json `
  --out pose_candidate.json `
  --max-translation-vggt-units <reviewed-limit> `
  --max-yaw-deg <reviewed-limit>
```

The limits must be chosen and recorded for each experiment; they are not silently
inferred from a furniture measurement. Any corrected result stays a candidate
until independently reviewed, frozen, and evaluated under the existing data
separation rules.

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
