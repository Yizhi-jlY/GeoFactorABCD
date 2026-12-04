# Module map and execution flow

## Main inference path

```text
RGB images / sampled video frames
  → Qwen semantic observations
  → SAM 3 instance masks
  → UniDepthV2 depth + VGGT cameras/depth/world points
  → shared coordinate-frame geometry and RGB point cloud
  → cross-view observations → physical_object_id
  → visible-surface cuboids and relative L/W/H
  → freeze/hash predictions
  → optional V2.5 room-anchor scale on frozen V2.1 geometry
  → metric dimension JSON/CSV and Viewer labels
```

## Source responsibilities

| Area | Source | Responsibility |
|---|---|---|
| Inference orchestration | `code/run_inference_lf2.py` | Run model workers and sequential geometry/export stages. |
| Model workers | `code/model_workers/` | Qwen, SAM 3, UniDepthV2, and VGGT inference. |
| Camera and point-cloud geometry | `code/geometry_core.py`, `code/build_scene_geometry.py`, `code/merge_vggt_chunks.py` | Coordinate transforms, chunk alignment, point-cloud fusion, floor and pose estimates. |
| Instance association | `code/associate_instances.py`, `code/reconcile_unique_instances.py` | Assign observations to a unique physical object and estimate visible-surface geometry. |
| Metric scale | `code/metric_scale/v21_cuboid_meter.py`, `v22_room_anchor.py`, `v22_length_anchor.py` | Estimate room scale from supplied room dimensions and convert available relative edges. |
| Export and visualization | `code/export_scene_glb.py`, `code/build_file_viewer.py`, `code/standalone_viewer_runtime.js`, `viewer_server.html` | Write scene/viewer outputs from frozen predictions. |
| Freeze and evaluation | `code/freeze_predictions*.py`, `code/evaluator.py`, `code/prepare_sealed_evaluation.py` | Protect predictions and evaluate after freeze; evaluator data stays external. |
| Batch execution | `code/test_dataset_batch/` | Prepare, run, freeze, and summarize per-room jobs. |

## Important implementation limits

- V2.5 attaches scale and dimensions to existing cuboids; it does not optimize the cuboid geometry jointly with images.
- Qwen is used for semantic observations, not iterative 3D parameter correction.
- Point-cloud operations fuse observed points; no tensor completion or generated hidden surfaces are implemented.
- Several algorithmic thresholds still exist in the preserved inference path. This repository snapshot removes inactive duplicate modules but does not label the current algorithm as gate-free.
- The standalone M0/A/B/M4 furniture-prior and fusion runner remains a separate research script and is not called by the V2.5 inference entry point.
