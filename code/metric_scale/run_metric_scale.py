from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from metric_scale.common import environment_record, read_json, sha256_file, write_json
from metric_scale.floorplan import floorplan_route_outputs
from metric_scale.furniture_prior import build_training_priors, estimate_furniture_scale
from metric_scale.fusion import fuse_route_a_and_b
from metric_scale.m0_baseline import audit_m0
from metric_scale.room_anchor import estimate_office_room_scale, load_metric_anchor_config


def _safe_config_snapshot(config: dict[str, Any], source_path: Path) -> dict[str, Any]:
    dims = config.get("room_anchors", {}).get("dimensions", {})
    return {
        "schema_version": config.get("schema_version"),
        "case_id": config.get("case_id"),
        "units": config.get("units"),
        "coordinate_frame": config.get("coordinate_frame"),
        "room_dimensions": {key: {"value_m": row.get("value_m"), "axis": row.get("axis"),
                                   "endpoints": row.get("endpoints"),
                                   "measurement_uncertainty_m": row.get("measurement_uncertainty_m"),
                                   "uncertainty_status": row.get("uncertainty_status"),
                                   "use_for_scale_calibration": row.get("use_for_scale_calibration"),
                                   "use_as_independent_test_target": row.get("use_as_independent_test_target")}
                           for key, row in dims.items()},
        "fitting": config.get("room_anchors", {}).get("fitting", {}),
        "floorplan_anchors": config.get("floorplan_anchors", {}),
        "furniture_prior_route": config.get("furniture_prior_route", {}),
        "data_isolation": config.get("data_isolation", {}),
        "snapshot_source": str(source_path),
        "snapshot_source_sha256": sha256_file(source_path),
        "source_document_not_opened": True,
    }


def _input_manifest(v21_root: Path, config_path: Path, arkit_root: Path) -> dict[str, Any]:
    fixed = ["FINAL_PREDICTIONS_FROZEN.json", "FINAL_PREDICTIONS_FROZEN.sha256", "predictions.json",
             "instance_associations.json", "scale_estimate.json", "room_reconstruction.json", "camera_poses.json",
             "camera_pose_refinement.json", "model_weights_manifest.json", "inference_image_list.csv"]
    fixed += ["REVIEW/camera_coordinate_audit.json"]
    files = []
    for rel in fixed:
        path = v21_root / rel
        if path.is_file():
            files.append({"path": str(path), "role": rel, "bytes": path.stat().st_size,
                          "sha256": sha256_file(path)})
    qwen_root = v21_root / "baseline_v2" / "inference_runs" / "run_001" / "model_outputs" / "qwen"
    qwen_files = sorted(qwen_root.glob("*.json")) if qwen_root.is_dir() else []
    for path in qwen_files:
        files.append({"path": str(path), "role": "existing_v21_qwen_observation_output",
                      "bytes": path.stat().st_size, "sha256": sha256_file(path)})
    split = arkit_root / "3dod_train_val_splits.csv"
    if split.is_file():
        files.append({"path": str(split), "role": "public_arkitscenes_3dod_split_manifest",
                      "bytes": split.stat().st_size, "sha256": sha256_file(split)})
        with split.open(encoding="utf-8-sig", newline="") as stream:
            train_rows = [r for r in csv.DictReader(stream) if r.get("fold", "").lower() == "training"]
        for row in train_rows:
            video_id = row["video_id"]
            annotation = arkit_root / video_id / video_id / f"{video_id}_3dod_annotation.json"
            if annotation.is_file():
                files.append({"path": str(annotation), "role": "public_arkitscenes_training_annotation",
                              "split": "Training", "video_id": video_id,
                              "bytes": annotation.stat().st_size, "sha256": sha256_file(annotation)})
    files.append({"path": str(config_path), "role": "user_allowed_metric_anchor_config",
                  "bytes": config_path.stat().st_size, "sha256": sha256_file(config_path)})
    return {"schema_version": "1.0", "data_isolation": {
                "office_furniture_measurements_read": False,
                "office_furniture_measurement_photos_read": False,
                "sealed_ground_truth_read_in_inference": False,
                "evaluator_outputs_read_before_freeze": False,
                "office_room_dimensions_read_only_from_metric_anchor_config": True,
                "qwen_generated_dimension_values_used": False,
                "public_prior_split_filter": "Training only"},
            "file_count": len(files), "files": files}


def _metric_predictions(v21_root: Path, fusion: dict[str, Any], furniture: dict[str, Any],
                        priors: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    source = read_json(v21_root / "predictions.json")
    scale = fusion.get("scale_for_approximate_object_display_m_per_vggt_unit")
    ci = fusion.get("display_scale_ci95") or [None, None]
    anchors = {x["physical_object_id"]: x for x in furniture.get("anchors", [])}
    supporting = []
    for anchor in furniture.get("anchors", []):
        p = priors.get("categories", {}).get(anchor["prior_category"], {})
        supporting.append({"physical_object_id": anchor["physical_object_id"],
                           "category": anchor["category_qwen"],
                           "prior_category": anchor["prior_category"],
                           "prior_sample_count": p.get("sample_count"),
                           "usable_qwen_view": anchor.get("usable_qwen_view", {}).get("view_id"),
                           "object_weight": anchor.get("object_weight")})
    objects = []
    segments = []
    for obj in source.get("objects", []):
        dims = obj.get("dimensions", {})
        rel: dict[str, Any] = {}
        estimated: dict[str, float | None] = {}
        intervals: dict[str, Any] = {}
        scale_intervals: dict[str, Any] = {}
        uncertainty: dict[str, Any] = {}
        axis_lines: list[dict[str, Any]] = []
        center = obj.get("center")
        local_axes = obj.get("local_axes") or {}
        center3 = [float(x) for x in center] if isinstance(center, list) and len(center) == 3 else None
        for axis in ("L", "W", "H"):
            record = dims.get(axis, {})
            r = record.get("observed_extent_relative")
            sigma = positive_float(record.get("uncertainty"))
            conf = record.get("confidence")
            if r is None:
                rel[axis] = None
                estimated[axis] = None
                intervals[axis] = None
                scale_intervals[axis] = None
                uncertainty[axis] = {"geometry_sigma_vggt_units": None,
                                     "scale_ci95_m_per_vggt_unit": ci,
                                     "scale_only_interval_95_m": None,
                                     "combined_interval_95_m": None}
                continue
            r = float(r)
            rel[axis] = {"value": r, "unit": "VGGT units",
                         "confidence": conf, "uncertainty": record.get("uncertainty"),
                         "identifiability": record.get("identifiability"),
                         "source_field": "OfficeBlind_V2.1 predictions.objects[].dimensions[].observed_extent_relative"}
            value_m = float(scale) * r if scale is not None else None
            estimated[axis] = value_m
            lo = float(ci[0]) * r if value_m is not None and ci and ci[0] is not None else None
            hi = float(ci[1]) * r if value_m is not None and ci and ci[1] is not None else None
            scale_intervals[axis] = [lo, hi] if lo is not None and hi is not None else None
            if value_m is not None and lo is not None and hi is not None and sigma is not None:
                pad = 1.96 * float(scale) * sigma
                combined = [max(0.0, lo - pad), hi + pad]
                intervals[axis] = combined
            else:
                combined = None
                intervals[axis] = None
            uncertainty[axis] = {"geometry_sigma_vggt_units": sigma,
                                 "scale_ci95_m_per_vggt_unit": ci,
                                 "scale_only_interval_95_m": scale_intervals[axis],
                                 "combined_interval_95_m": combined,
                                 "interval_scope": "scale bootstrap plus propagated geometry sigma" if combined else "scale bootstrap only or unavailable"}
            vector = _axis_vector(local_axes.get(axis))
            if vector and center3:
                p0 = [center3[j] - 0.5 * r * vector[j] for j in range(3)]
                p1 = [center3[j] + 0.5 * r * vector[j] for j in range(3)]
                line = {"physical_object_id": obj["physical_object_id"], "axis": axis,
                        "relative_length_vggt_units": r,
                        "relative_endpoints_vggt_units": [p0, p1],
                        "axis_source": "V2.1 observed_surface_obb local_axes" if obj.get("geometry_model") == "observed_surface_obb" else "V2.1 observed_wall_plane basis"}
                if scale is not None:
                    line["estimated_length_m"] = float(scale) * r
                    line["estimated_endpoints_m"] = [[float(scale) * x for x in p0],
                                                      [float(scale) * x for x in p1]]
                else:
                    line["estimated_length_m"] = None
                    line["estimated_endpoints_m"] = None
                axis_lines.append(line)
        obj_anchor = anchors.get(obj.get("physical_object_id"))
        obj_support = ([{"type": "furniture_prior_anchor", "physical_object_id": obj_anchor["physical_object_id"],
                         "prior_category": obj_anchor["prior_category"],
                         "sample_count": priors.get("categories", {}).get(obj_anchor["prior_category"], {}).get("sample_count"),
                         "view_id": obj_anchor.get("usable_qwen_view", {}).get("view_id")}]
                       if obj_anchor else [])
        obj_support.extend({"type": "global_furniture_scale_anchor", **x} for x in supporting)
        per_object = {"physical_object_id": obj["physical_object_id"],
                      "category": obj.get("category"), "name": obj.get("name"),
                      "relative_dimensions": rel,
                      "estimated_dimensions_m": estimated,
                      "estimated_dimensions_interval95_m": intervals,
                      "estimated_dimensions_scale_interval95_m": scale_intervals,
                      "uncertainty": uncertainty,
                      "scale_source": fusion.get("display_scale_source"),
                      "scale_confidence": fusion.get("display_scale_confidence"),
                      "scale_status": "approximate_estimated_not_measured" if scale is not None else "no_metric_scale",
                      "identifiability": ("prior_supported_low_confidence" if scale is not None and any(v is not None for v in rel.values())
                                           else "not_identifiable_axis_unobserved" if scale is not None
                                           else "not_metric_identifiable"),
                      "supporting_anchors": obj_support,
                      "geometry_model": obj.get("geometry_model"),
                      "surface_completeness": obj.get("surface_completeness"),
                      "n_observed_views": obj.get("observed_views"),
                      "axis_segments": axis_lines,
                      "used_ground_truth": False}
        objects.append(per_object)
        segments.extend(axis_lines)
    document = {"schema_version": "1.0", "source_prediction": str(v21_root / "predictions.json"),
                "scale_m_per_vggt_unit": scale, "scale_ci95": ci,
                "scale_source": fusion.get("display_scale_source"),
                "scale_confidence": fusion.get("display_scale_confidence"),
                "status": fusion.get("status"), "metric_labels_enabled": False,
                "objects": objects, "used_ground_truth": False}
    evaluator_objects = []
    for item in objects:
        dims = item["estimated_dimensions_m"]
        row = {"physical_object_id": item["physical_object_id"],
               "category": item["category"], "name": item["name"],
               "L": dims.get("L"), "W": dims.get("W"), "H": dims.get("H"),
               "scale_source": item["scale_source"],
               "scale_confidence": item["scale_confidence"],
               "estimated_dimensions_m": dims,
               "estimated_dimensions_interval95_m": item["estimated_dimensions_interval95_m"],
               "confidence": item["scale_confidence"],
               "ground_truth_used": False}
        for axis in ("L", "W", "H"):
            confidence = item["relative_dimensions"].get(axis)
            row[f"{axis}_confidence"] = confidence.get("confidence") if confidence else None
        evaluator_objects.append(row)
    evaluator_doc = {"room_id": source.get("room_id"), "room_type": source.get("room_type"),
                     "scale_status": "estimated_not_measured", "units": "metres (approximate estimate)",
                     "protocol_id": "v2_3_metric_scale", "ground_truth_used": False,
                     "objects": evaluator_objects}
    return document, {"predictions": evaluator_doc, "segments": {"schema_version": "1.0",
            "coordinate_frame": "V2.1 R01; X/Y horizontal, Z up; metric endpoints scaled from VGGT units",
            "units": "VGGT units and estimated metres", "segments": segments,
            "ground_truth_used": False}}


def _axis_vector(value: Any) -> list[float] | None:
    if not isinstance(value, list) or len(value) not in (2, 3):
        return None
    vector = [float(x) for x in value]
    if len(vector) == 2:
        vector.append(0.0)
    norm = math.sqrt(sum(x * x for x in vector))
    if not math.isfinite(norm) or norm <= 1e-10:
        return None
    return [x / norm for x in vector]


def _write_csv(path: Path, objects: list[dict[str, Any]]) -> None:
    fields = ["physical_object_id", "category", "name", "L_relative_vggt", "W_relative_vggt", "H_relative_vggt",
              "L_estimated_m", "W_estimated_m", "H_estimated_m", "scale_source", "scale_confidence",
              "identifiability", "scale_status"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for obj in objects:
            row = {"physical_object_id": obj["physical_object_id"], "category": obj["category"],
                   "name": obj["name"], "scale_source": obj["scale_source"],
                   "scale_confidence": obj["scale_confidence"],
                   "identifiability": obj["identifiability"], "scale_status": obj["scale_status"]}
            for axis in ("L", "W", "H"):
                rel = obj["relative_dimensions"].get(axis)
                row[f"{axis}_relative_vggt"] = rel.get("value") if rel else None
                row[f"{axis}_estimated_m"] = obj["estimated_dimensions_m"].get(axis)
            writer.writerow(row)


def _write_report(path: Path, m0: dict[str, Any], room: dict[str, Any], plan: dict[str, Any],
                  furniture: dict[str, Any], fusion: dict[str, Any],
                  object_doc: dict[str, Any], priors: dict[str, Any]) -> None:
    lines = ["# GeoFactor OfficeBlind V2.3 尺度恢复实验报告", "",
             "## 状态", "",
             f"- M0：{m0['scale_m_per_vggt_unit']:.6f} m/VGGT unit；95% view bootstrap CI {m0['scale_ci95_m_per_vggt_unit']}；跨视角 log-MAD {m0['between_view_log_mad']:.3f}；置信度 {m0['confidence']}；metric labels 关闭。",
             f"- M1 房间锚：{room['status']}；只有 partial extent 诊断候选 {room.get('diagnostic_candidate_scale_m_per_vggt_unit')}，不接受为校准值。",
             f"- M2 户型图：{plan['scale_route_A_floorplan.json']['status']}；{plan['scale_route_A_floorplan.json']['reason']}",
             f"- M3 家具先验：{furniture['status']}；{furniture.get('n_unique_physical_objects', 0)} 个唯一物体，{furniture.get('n_categories', 0)} 个类别；尺度候选 {furniture.get('scale_m_per_vggt_unit')}，95% bootstrap CI {furniture.get('scale_ci95')}；置信度 {furniture.get('confidence')}。",
             f"- M4 A+B：{fusion['status']}；融合尺度 {fusion.get('scale_fused_m_per_vggt_unit')}；仅供 approximate object display 的尺度为 {fusion.get('scale_for_approximate_object_display_m_per_vggt_unit')}。",
             "- 所有米制对象值标记为 estimated/approximate；没有任何办公室家具实测值进入推理。", "",
             "## M0 诊断", "",
             "VGGT depth 与 world points 保持任意尺度；UniDepth 输出名义米制深度，但在该办公室没有 LiDAR/尺量进行绝对尺度验证。V2.1 将 `[R|t]` 作为 world-to-camera，OpenCV 相机轴；camera-to-world 为逆变换。M0 的深度比值直接在同一 518×518 pad 像素域估计，位姿影响主要经 VGGT 的 per-view 深度/分块对齐和后续几何传播。", "",
             f"视角残差范围 {m0['residual_summary']['min_per_view_median']:.3f} 至 {m0['residual_summary']['max_per_view_median']:.3f} log units。camera bootstrap 量化视角间抽样变化，但不包含 UniDepth/VGGT 共享模型偏差或相关系统误差。放宽 PnP 后中心尺度约 {m0['camera_pose_sensitivity']['relaxed_scale']:.3f}，但 MAD 从 {m0['between_view_log_mad']:.3f} 增至 {m0['camera_pose_sensitivity']['relaxed_between_view_log_mad']:.3f} 且 confidence 变为 unreliable，因此未采用。", "",
             f"M0 与 M3 家具先验尺度差异 {fusion['m0_baseline_diagnostic'].get('relative_scale_difference_percent'):.1f}%（绝对 log-scale gap {fusion['m0_baseline_diagnostic'].get('absolute_log_scale_gap'):.3f}），超过预设冲突诊断门限 {fusion['m0_baseline_diagnostic'].get('conflict_log_tolerance'):.2f}；M0 保持基线，未参与 M4 融合，也未据此调整 B。", "",
             "## A 路线完整度", "",
             f"V2.1 房间范围状态为 `{room['extent_status']}`，分位范围 {room.get('extent_quantiles')}；表面状态 `{room['surface_status']}`。R01 X/Y 未与配置门墙轴注册，房间几何不完整，A1 数值只是观测范围诊断，不可被解释为全屋长度/宽度拟合。配置里 measurement uncertainty 为空，未假设为零；权重敏感性见 `scale_route_A_office.json`。", "",
             "## B 路线先验与纳入规则", "",
             f"公开训练先验来自本机 ARKitScenes 3DOD Training 子集：{priors['dataset_audit']['local_training_scene_count_used']} 个场景、{priors['dataset_audit']['valid_object_count']} 个有效 OBB。每类每轴同时存算术均值/标准差和对数正态参数。Qwen 仅供类别与可见性；几何尺度数字只从先验库读取。对象须有至少一个 Qwen full 且未截断视角、完整三轴不确定度、非 fixed structure 与 observed-surface OBB；partial surface 使用配置权重 {furniture.get('partial_surface_weight')}，同一 physical_object_id 只计一次。", "",
             "小样本/类别映射限制、逐对象贡献和类别消融见 `scale_route_B_furniture_prior.json`、`scale_prior_ablation.json`。没有先验的类不虚构尺寸统计。", "",
             "## 对象输出与评测", "",
             f"输出 {len(object_doc['objects'])} 个唯一对象、{sum(len(x['axis_segments']) for x in object_doc['objects'])} 条可缩放的 3D 轴线段。线段来自 V2.1 的 observed-surface OBB 或 observed wall-plane 轴；不可观察厚度仍为空。逐对象数值在 `object_metric_dimensions.csv` 与 `object_metric_dimensions.json`。", "",
             "预测冻结前未读取 sealed evaluator/评测结果。独立家具评测应在冻结 SHA-256 后运行；房间尺寸输入不作为房间预测准确率证据。", "",
             "## 数据边界", "",
             "本次未打开办公室家具软尺表/照片、sealed Ground Truth 或其 evaluator 输出；未启动 Qwen/SAM3/UniDepth/VGGT 前向或 GPU。详见 `input_manifest.json` 与 `run.json`。", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def _write_independent_evaluator_inputs(run_root: Path, v21_root: Path,
                                        evaluator_doc: dict[str, Any]) -> None:
    fields = ["physical_object_id", "room_id", "room_type", "category", "name", "L", "W", "H",
              "L_confidence", "W_confidence", "H_confidence", "L_uncertainty", "W_uncertainty", "H_uncertainty",
              "scale_source", "scale_confidence", "surface_completeness"]
    with (run_root / "furniture_dimensions.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for obj in evaluator_doc.get("objects", []):
            row = {"physical_object_id": obj.get("physical_object_id"), "room_id": evaluator_doc.get("room_id"),
                   "room_type": evaluator_doc.get("room_type"), "category": obj.get("category"),
                   "name": obj.get("name"), "scale_source": obj.get("scale_source"),
                   "scale_confidence": obj.get("scale_confidence"), "surface_completeness": "partial_observed_surface"}
            for axis in ("L", "W", "H"):
                row[axis] = obj.get(axis)
                row[f"{axis}_confidence"] = obj.get(f"{axis}_confidence")
                row[f"{axis}_uncertainty"] = None
            writer.writerow(row)
    v21_room = read_json(v21_root / "room_reconstruction.json")
    # Deliberately keep the room in VGGT units so calibrated room dimensions cannot be scored as independent predictions.
    room_eval = {"room_id": v21_room.get("room_id"), "room_type": v21_room.get("room_type"),
                 "units": "VGGT arbitrary units", "scale_status": "not_metric_identifiable",
                 "room_extent_horizontal_vertical": v21_room.get("room_extent_horizontal_vertical"),
                 "source": "V2.1 partial point-cloud extent", "ground_truth_used": False,
                 "room_length_width_calibration_inputs_excluded_from_accuracy": True}
    write_json(run_root / "room_reconstruction.json", room_eval)
    shutil.copy2(v21_root / "instance_associations.json", run_root / "instance_associations.json")


def run(args: argparse.Namespace) -> dict[str, Any]:
    v21_root = args.v21_root.resolve()
    config_path = args.metric_config.resolve()
    arkit_root = args.arkit_root.resolve()
    out_root = args.out_root.resolve()
    run_root = out_root / "runs" / args.run_id
    if run_root.exists():
        raise FileExistsError(f"run directory already exists; refusing to overwrite: {run_root}")
    run_root.mkdir(parents=True, exist_ok=True)
    for filename in ("FINAL_PREDICTIONS_FROZEN.json", "FINAL_PREDICTIONS_FROZEN.sha256", "predictions.json",
                     "instance_associations.json", "scale_estimate.json", "room_reconstruction.json",
                     "camera_poses.json", "camera_pose_refinement.json", "model_weights_manifest.json",
                     "inference_image_list.csv", "REVIEW/camera_coordinate_audit.json"):
        if not (v21_root / filename).is_file():
            raise FileNotFoundError(v21_root / filename)
    frozen_path = v21_root / "FINAL_PREDICTIONS_FROZEN.json"
    frozen_sha = v21_root / "FINAL_PREDICTIONS_FROZEN.sha256"
    expected = frozen_sha.read_text(encoding="ascii").strip().split()[0]
    if sha256_file(frozen_path) != expected:
        raise RuntimeError("V2.1 freeze manifest hash does not match its SHA-256 file")
    v21_frozen = read_json(frozen_path)
    if v21_frozen.get("ground_truth_used_for_inference") is not False:
        raise RuntimeError("V2.1 prediction manifest does not assert ground_truth_used_for_inference=false")
    config = load_metric_anchor_config(config_path)
    if config.get("case_id") != args.case_id:
        raise ValueError(f"config case_id={config.get('case_id')} differs from requested case_id={args.case_id}")

    out_root.mkdir(parents=True, exist_ok=True)
    safe_snapshot = _safe_config_snapshot(config, config_path)
    config_snapshot_path = out_root / "config" / "metric_anchor_config.yaml"
    try:
        import yaml
        snapshot_text = yaml.safe_dump(safe_snapshot, allow_unicode=True, sort_keys=False)
    except ImportError:
        config_snapshot_path = out_root / "config" / "metric_anchor_config.json"
        snapshot_text = None
    if snapshot_text is None:
        if config_snapshot_path.exists():
            if read_json(config_snapshot_path) != safe_snapshot:
                raise FileExistsError("existing V2.3 metric config snapshot differs; refusing to overwrite")
        else:
            write_json(config_snapshot_path, safe_snapshot)
    elif config_snapshot_path.exists():
        if config_snapshot_path.read_text(encoding="utf-8") != snapshot_text:
            raise FileExistsError("existing V2.3 metric config snapshot differs; refusing to overwrite")
    else:
        config_snapshot_path.parent.mkdir(parents=True, exist_ok=True)
        config_snapshot_path.write_text(snapshot_text, encoding="utf-8")

    inputs = _input_manifest(v21_root, config_path, arkit_root)
    write_json(run_root / "input_manifest.json", inputs)
    m0 = audit_m0(v21_root)
    write_json(run_root / "scale_route_M0_depth_baseline.json", m0)
    room = estimate_office_room_scale(config_path, v21_root / "room_reconstruction.json",
                                      v21_root / "REVIEW" / "camera_coordinate_audit.json")
    write_json(run_root / "scale_route_A_office.json", room)

    floor_outputs = floorplan_route_outputs(config)
    for name, data in floor_outputs.items():
        write_json(run_root / name, data)
    plan_route = floor_outputs["scale_route_A_floorplan.json"]

    priors = build_training_priors(arkit_root)
    prior_path = run_root / "furniture_size_priors.json"
    write_json(prior_path, priors)
    furniture, side = estimate_furniture_scale(v21_root, priors, seed=args.seed,
                                               bootstrap_replicates=args.bootstrap,
                                               partial_surface_weight=args.partial_surface_weight,
                                               huber_delta=args.huber_delta)
    write_json(run_root / "scale_route_B_furniture_prior.json", furniture)
    write_json(run_root / "scale_prior_ablation.json", side["ablation"])
    write_json(run_root / "furniture_prior_object_eligibility.json", side["decisions"])

    fusion = fuse_route_a_and_b(room, plan_route, furniture,
                                conflict_log_tolerance=args.conflict_log_tolerance)
    m0_b_gap = (abs(math.log(m0["scale_m_per_vggt_unit"] / furniture["scale_m_per_vggt_unit"]))
                if m0.get("scale_m_per_vggt_unit") and furniture.get("scale_m_per_vggt_unit") else None)
    fusion["m0_baseline_diagnostic"] = ({"status": "m0_vs_furniture_prior_scale_disagreement"
                                         if m0_b_gap is not None and m0_b_gap > args.conflict_log_tolerance
                                         else "m0_vs_furniture_prior_within_tolerance" if m0_b_gap is not None
                                         else "comparison_unavailable",
                                         "m0_scale_m_per_vggt_unit": m0.get("scale_m_per_vggt_unit"),
                                         "furniture_prior_scale_m_per_vggt_unit": furniture.get("scale_m_per_vggt_unit"),
                                         "absolute_log_scale_gap": m0_b_gap,
                                         "relative_scale_difference_percent": (abs(m0["scale_m_per_vggt_unit"] / furniture["scale_m_per_vggt_unit"] - 1.0) * 100.0
                                                                               if m0_b_gap is not None else None),
                                         "conflict_log_tolerance": args.conflict_log_tolerance,
                                         "used_for_fusion": False,
                                         "reason": "M0 is retained as a baseline and is not part of the A+B fusion objective."})
    write_json(run_root / "scale_route_M4_fusion.json", fusion)
    comparison = {"routes": {
        "M0_unidepth_vggt": {"scale": m0.get("scale_m_per_vggt_unit"), "ci95": m0.get("scale_ci95_m_per_vggt_unit"),
                             "confidence": m0.get("confidence"), "accepted_metric_labels": False},
        "M1_room_anchor": {"scale": room.get("diagnostic_candidate_scale_m_per_vggt_unit"),
                           "accepted_metric_anchor": room.get("accepted_for_metric_fusion"),
                           "status": room.get("status")},
        "M2_floorplan": {"scale": plan_route.get("scale_m_per_vggt_unit"), "status": plan_route.get("status")},
        "M3_furniture_prior": {"scale": furniture.get("scale_m_per_vggt_unit"), "ci95": furniture.get("scale_ci95"),
                                "confidence": furniture.get("confidence"), "n_objects": furniture.get("n_unique_physical_objects")},
        "M4_A_plus_B": {"scale": fusion.get("scale_fused_m_per_vggt_unit"), "status": fusion.get("status"),
                        "display_scale": fusion.get("scale_for_approximate_object_display_m_per_vggt_unit")}},
        "baseline_vs_furniture_prior_diagnostic": fusion["m0_baseline_diagnostic"],
        "used_as_accuracy_evidence": {"room_length_m": False, "room_width_m": False},
        "used_ground_truth": False}
    write_json(run_root / "scale_comparison.json", comparison)

    object_doc, aux = _metric_predictions(v21_root, fusion, furniture, priors)
    write_json(run_root / "object_metric_dimensions.json", object_doc)
    write_json(run_root / "predictions_metric.json", aux["predictions"])
    write_json(run_root / "object_axis_segments_metric.json", aux["segments"])
    _write_csv(run_root / "object_metric_dimensions.csv", object_doc["objects"])
    _write_independent_evaluator_inputs(run_root, v21_root, aux["predictions"])
    _write_report(run_root / "report.md", m0, room, floor_outputs, furniture, fusion, object_doc, priors)

    code_root = Path(__file__).resolve().parent
    code_hashes = [{"path": str(p.relative_to(out_root)), "sha256": sha256_file(p), "bytes": p.stat().st_size}
                   for p in sorted(code_root.glob("*.py"))]
    outputs = []
    for p in sorted(run_root.rglob("*")):
        if p.is_file() and p.name != "run.json":
            outputs.append({"relative_path": p.relative_to(out_root).as_posix(),
                            "bytes": p.stat().st_size, "sha256": sha256_file(p)})
    outputs.append({"relative_path": prior_path.relative_to(out_root).as_posix(),
                    "bytes": prior_path.stat().st_size,
                    "sha256": sha256_file(prior_path)})
    run_record = {"schema_version": "1.0", "run_id": args.run_id,
                  "created_at_utc": datetime.now(timezone.utc).isoformat(),
                  "status": "COMPLETED_WITH_PARTIAL_OR_LOW_CONFIDENCE_ROUTES",
                  "case_id": args.case_id, "v21_root": str(v21_root),
                  "config_snapshot": str(config_snapshot_path.relative_to(out_root)),
                  "input_manifest": "runs/" + args.run_id + "/input_manifest.json",
                  "input_manifest_sha256": sha256_file(run_root / "input_manifest.json"),
                  "config_source_sha256": sha256_file(config_path),
                  "code_sha256": code_hashes,
                  "environment": environment_record(),
                  "config": {"seed": args.seed, "bootstrap_replicates": args.bootstrap,
                             "huber_delta_standardized": args.huber_delta,
                             "partial_surface_weight": args.partial_surface_weight,
                             "conflict_log_tolerance": args.conflict_log_tolerance,
                             "metric_labels_enabled": False},
                  "freeze_and_evaluation": {"v21_frozen_predictions_verified_read_only": True,
                                             "v23_prediction_freeze_created": False,
                                             "independent_evaluator_run": False,
                                             "evaluator_output_used_for_tuning": False},
                  "data_isolation": inputs["data_isolation"],
                  "output_files": outputs,
                  "used_ground_truth": False}
    write_json(run_root / "run.json", run_record)
    return run_record


def positive_float(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) and result > 0 else None


def main() -> int:
    parser = argparse.ArgumentParser(description="Run OfficeBlind V2.3 metric scale routes using V2.1 frozen outputs.")
    parser.add_argument("--v21-root", type=Path, required=True)
    parser.add_argument("--metric-config", type=Path, required=True)
    parser.add_argument("--arkit-root", type=Path, required=True)
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument("--case-id", default="office_235")
    parser.add_argument("--run-id", default="office_235_run_001")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--partial-surface-weight", type=float, default=0.5)
    parser.add_argument("--huber-delta", type=float, default=1.5)
    parser.add_argument("--conflict-log-tolerance", type=float, default=0.20)
    args = parser.parse_args()
    record = run(args)
    print(json.dumps({"status": record["status"], "run_id": record["run_id"],
                      "output_root": str(args.out_root.resolve() / "runs" / args.run_id),
                      "input_files": len(record["output_files"]), "gpu_used": False}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
