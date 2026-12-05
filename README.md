# GeoFactor OfficeBlind V2.5

V2.5 processes multi-view room images into RGB point clouds, cross-view object instances, V2.1-compatible cuboids, optional metric dimensions, and a WebGL viewer. The metric workflow adds scale metadata to frozen V2.1 geometry; it does not refit the original cuboid centers or axes.

## Data and model setup

This repository contains source code, tests, and configuration templates. It does not contain room photos, video, floorplans, model weights, predictions, furniture measurements, or evaluator data. Place those inputs in a separate local workspace and record only paths that you are authorized to use. Never mount the sealed evaluator directory during inference.

Install the Python dependencies required by the selected stages, then run the model and metric entry points from the project root:

```powershell
python -m pip install -r requirements_metric_scale.txt
python -m unittest discover -s code/tests -v
python code/run_inference_lf2.py --help
python code/run_v25_metric_workflow.py --help
```

The metric workflow requires a local V2.1 frozen prediction set and explicit room dimensions. Supply only the dimensions intended as calibration anchors; no office-specific values are included in this repository. A room dimension used for calibration is not an independent accuracy target.

## Models and stages

- Qwen3-VL produces 2D semantic observations and visibility descriptions.
- SAM 3 uses Qwen boxes as prompts to produce instance masks.
- UniDepthV2 estimates per-image depth and confidence.
- VGGT estimates multi-view camera parameters, depth, and world point maps in a relative coordinate scale.
- ORB and RANSAC features support view geometry and object association.
- `metric_scale/v21_cuboid_meter.py` converts available relative V2.1 cuboid edges with a room-scale route and preserves unavailable values as null.
- The viewer reads predictions and presents object boxes, line segments, RGB points, and approximate metric labels.

The current V2.5 implementation does not contain Qwen-to-3D iterative feedback, a global joint camera/object optimizer, or matrix/tensor point-cloud completion. The metric estimates are approximate model outputs, not measurements.

## V3 geometry refinement research candidate

An isolated optional V3 candidate adapter for VGGT-SLAM 2.0, relation-aware mask-supported refitting, 3D-to-2D diagnostics, and fixed-camera reprojection gating is documented in [`docs/V3_GEOMETRY_REFINEMENT_VGGT_SLAM.md`](docs/V3_GEOMETRY_REFINEMENT_VGGT_SLAM.md). It writes a separate frozen candidate and does not change the V2.5 or V3 baseline workflow by default.

## V3.1 all-object error review (frozen lineage)

`code/v3_1/all_object_error_review.py` reads only a SHA-256-frozen V3 prediction and post-freeze measurement/mapping files. It emits exactly one row for every predicted physical object, with per-axis errors and object MAPE when a reviewed one-to-one mapping and complete measured dimensions exist. Unmeasured or ambiguous items remain visible with a null MAPE and an explicit reason. The V3.1 review excludes room dimensions used as calibration anchors and never changes predictions.

## V3.2 automatic metric-scale release

The current versioned metric workflow is in [`code/v3_2`](code/v3_2/README.md). It supports Qwen-read floorplan dimensions, Qwen furniture-size priors, image-only MapAnything candidates, route-conflict reporting, a single shared VGGT-to-metre scale, and SHA-256-frozen per-object dimension/MAPE reviews. It can replay frozen V3.1 inputs while emitting V3.2 protocol and freeze identifiers; the V3.1 code and predictions remain unchanged.

Office235 is treated as development data. Its fitted scale and MAPE are in-sample development results, not independent test accuracy. The V3.2 release does not include private room/media/measurement data, model weights, or run outputs, and does not claim new end-to-end upstream image inference.

## Metric input template

Edit `config/metric_scale_v25/metric_anchor_config.yaml` locally or pass anchors to the metric workflow. Values are null in the committed template. Do not commit private room dimensions or run-specific anchor files.

## Research runner scope

The original source tree retains the standalone M0/A/B/M4 research runner for reproducibility. It is not imported or called by the V2.5 inference entry point. The shared dataset split file, furniture priors, and run outputs are not included in this source-only release.
