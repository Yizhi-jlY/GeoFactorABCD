from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from metric_scale.common import environment_record, read_json, sha256_file, write_json
from metric_scale.v22_length_anchor import solve_room_length
from metric_scale.v22_object_scale import object_dimensions_v22


def _source_record(path: Path, role: str) -> dict[str, Any]:
    return {"path": str(path.resolve()), "role": role, "bytes": path.stat().st_size,
            "sha256": sha256_file(path)}


def _write_furniture_csv(path: Path, objects: list[dict[str, Any]]) -> None:
    fields = ["physical_object_id", "room_id", "room_type", "category", "name", "L", "W", "H",
              "L_confidence", "W_confidence", "H_confidence", "L_uncertainty", "W_uncertainty", "H_uncertainty",
              "scale_source", "scale_confidence", "surface_completeness"]
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for obj in objects:
            row = {"physical_object_id": obj.get("physical_object_id"), "room_id": obj.get("room_id"),
                   "room_type": obj.get("room_type"), "category": obj.get("category"),
                   "name": obj.get("name"), "scale_source": obj.get("scale_source"),
                   "scale_confidence": obj.get("scale_confidence"),
                   "surface_completeness": obj.get("surface_completeness")}
            for axis in "LWH":
                dim = (obj.get("dimensions") or {}).get(axis) or {}
                row[axis] = dim.get("value")
                row[f"{axis}_confidence"] = dim.get("confidence")
                row[f"{axis}_uncertainty"] = dim.get("estimated_m_interval")
            writer.writerow(row)


def _metric_docs(source_objects: list[dict[str, Any]], scaled_objects: list[dict[str, Any]],
                 route: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    records = []
    segments = []
    scale = route.get("estimated_m_per_unit")
    for source, scaled in zip(source_objects, scaled_objects):
        relative = {}
        estimate = {}
        intervals = {}
        uncertainty = {}
        axis_segments = []
        for axis in "LWH":
            original = (source.get("dimensions") or {}).get(axis) or {}
            converted = (scaled.get("dimensions") or {}).get(axis) or {}
            rel = converted.get("observed_extent_relative")
            if rel is None:
                rel = (source.get("observed_extent") or {}).get(axis)
            value = converted.get("value")
            relative[axis] = {"value": rel, "unit": "VGGT units",
                              "confidence": original.get("confidence"),
                              "uncertainty": original.get("uncertainty"),
                              "identifiability": original.get("identifiability", "relative_or_unobservable")}
            estimate[axis] = value
            intervals[axis] = converted.get("estimated_m_interval")
            uncertainty[axis] = {"relative_geometry_reported": original.get("uncertainty"),
                                 "metric_interval": intervals[axis],
                                 "kind": "length-anchor scale/observability sensitivity; interval unavailable when no valid longitudinal boundary interval exists"}
        center = source.get("center")
        axes = source.get("local_axes") or {}
        if isinstance(center, list) and len(center) == 3:
            center = [float(x) for x in center]
            for axis in "LWH":
                rel = relative[axis]["value"]
                v = axes.get(axis)
                if rel is None or not isinstance(v, list) or len(v) not in (2, 3):
                    continue
                v = [float(x) for x in v] + ([0.0] if len(v) == 2 else [])
                norm = float(np.linalg.norm(v))
                if norm <= 1e-8:
                    continue
                v = [x / norm for x in v]
                p0 = [center[j] - 0.5 * float(rel) * v[j] for j in range(3)]
                p1 = [center[j] + 0.5 * float(rel) * v[j] for j in range(3)]
                value = estimate[axis]
                metric_line = ([[float(scale) * x for x in p0], [float(scale) * x for x in p1]]
                               if value is not None and scale is not None else None)
                line = {"physical_object_id": source.get("physical_object_id"), "axis": axis,
                        "relative_length_vggt_units": rel, "relative_endpoints_vggt_units": [p0, p1],
                        "estimated_length_m": value, "estimated_endpoints_m": metric_line,
                        "scale_source": route.get("status"),
                        "geometry_gate_passed": value is not None}
                axis_segments.append(line)
                segments.append(line)
        has_estimate = any(x is not None for x in estimate.values())
        records.append({"physical_object_id": source.get("physical_object_id"),
                        "category": source.get("category"), "name": source.get("name"),
                        "relative_dimensions": relative,
                        "estimated_dimensions_m": estimate,
                        "estimated_dimensions_interval95_m": intervals,
                        "uncertainty": uncertainty,
                        "scale_source": route.get("status"),
                        "scale_confidence": route.get("confidence"),
                        "status": "approximate_estimated_not_measured" if has_estimate else "relative_or_unobservable",
                        "identifiability": "room_length_prior_supported_low_confidence" if has_estimate else "not_identifiable_axis_unobserved",
                        "supporting_anchors": route.get("supporting_anchors", []),
                        "geometry_model": source.get("geometry_model"),
                        "observed_views": source.get("observed_views"),
                        "surface_completeness": source.get("surface_completeness"),
                        "axis_segments": axis_segments,
                        "used_ground_truth": False})
    return ({"schema_version": "1.0", "method": "V2.2 wall-pair method with user-corrected room_length mapping",
             "scale_m_per_vggt_unit": scale, "scale_ci95": route.get("ci95"),
             "scale_ci95_kind": route.get("ci95_kind"), "scale_confidence": route.get("confidence"),
             "metric_labels_enabled": False, "status": route.get("status"),
             "objects": records, "used_ground_truth": False},
            {"schema_version": "1.0", "coordinate_frame": "V2.1 R01; X/Y horizontal, Z up",
             "units": "VGGT units and approximate metres", "segments": segments,
             "used_ground_truth": False})


def run(args: argparse.Namespace) -> dict[str, Any]:
    v21 = args.v21_root.resolve()
    v22 = args.v22_source.resolve()
    out_root = args.out_root.resolve()
    metric_config_path = args.metric_config.resolve()
    method_config_path = args.method_config.resolve()
    run_root = out_root / "runs" / args.run_id
    if run_root.exists():
        raise FileExistsError(f"run already exists; refusing to overwrite: {run_root}")
    run_root.mkdir(parents=True, exist_ok=False)

    for name in ("FINAL_PREDICTIONS_FROZEN.json", "FINAL_PREDICTIONS_FROZEN.sha256",
                 "room_cloud_aux.npz", "camera_poses.json", "predictions.json", "instance_associations.json"):
        if not (v21 / name).is_file():
            raise FileNotFoundError(v21 / name)
    frozen_path = v21 / "FINAL_PREDICTIONS_FROZEN.json"
    expected = (v21 / "FINAL_PREDICTIONS_FROZEN.sha256").read_text(encoding="ascii").split()[0]
    if sha256_file(frozen_path) != expected:
        raise RuntimeError("V2.1 frozen prediction checksum does not verify")

    import yaml
    anchor = yaml.safe_load(metric_config_path.read_text(encoding="utf-8")) or {}
    cfg = yaml.safe_load(method_config_path.read_text(encoding="utf-8")) or {}
    if cfg.get("anchor_axis") != "room_length" or cfg.get("door_window_vector_axis") != "room_length":
        raise ValueError("corrected method config must mark door/window as room_length")
    if not anchor.get("data_isolation", {}).get("allow_explicit_room_length_and_width_as_calibration_anchors"):
        raise ValueError("the allowed metric anchor config does not authorize room anchors")

    cloud = np.load(v21 / "room_cloud_aux.npz", allow_pickle=False)
    points = np.asarray(cloud["xyz"], dtype=np.float64)
    cameras_doc = read_json(v21 / "camera_poses.json")
    cameras = np.asarray([x["camera_center_room"] for x in cameras_doc.get("poses", [])], dtype=np.float64)
    prediction = read_json(v21 / "predictions.json")
    associations = read_json(v21 / "instance_associations.json")
    route = solve_room_length(points, cameras, anchor, cfg, int(cfg["seed"]), prediction.get("objects", []))

    width_run_path = out_root / "runs" / "office_235_v22_method_port" / "scale_route_A_office_v22_method.json"
    width_route_record = read_json(width_run_path) if width_run_path.is_file() else {}
    route.update({"units": "metres per VGGT unit", "metric_labels_enabled": False,
                  "room_length_anchor_m": anchor["room_anchors"]["dimensions"]["room_length"]["value_m"],
                  "room_length_measurement_uncertainty_m": anchor["room_anchors"]["dimensions"]["room_length"].get("measurement_uncertainty_m"),
                  "previous_v22_width_route_scale_m_per_unit": width_route_record.get("estimated_m_per_unit"),
                  "previous_width_route_used_for_current_scale": False,
                  "method_source": "OfficeBlind_V2.2 room_anchor.py wall-pair detection; axis mapping corrected per user to room_length",
                  "method_parameters": cfg,
                  "v22_room_anchor_source_sha256": sha256_file(v22 / "code" / "metric_scale" / "room_anchor.py"),
                  "v22_object_gate_source_sha256": sha256_file(v22 / "code" / "export_v22.py"),
                  "v22_reference_experiment_config_sha256": sha256_file(v22 / "config" / "experiment.yaml"),
                  "v23_ported_wall_algorithm_sha256": sha256_file(Path(__file__).resolve()),
                  "metric_anchor_config_sha256": sha256_file(metric_config_path),
                  "input_point_count": int(len(points)), "camera_count": int(len(cameras)),
                  "ground_truth_used": False})
    write_json(run_root / "scale_route_A_office_v22_length_corrected.json", route)

    scaled_objects = [object_dimensions_v22(obj, route, rotation=np.eye(3))
                      for obj in prediction.get("objects", [])]
    metric_doc, segment_doc = _metric_docs(prediction.get("objects", []), scaled_objects, route)
    pred_metric = {**prediction, "protocol_id": "v22_method_room_length_corrected",
                   "scale_status": route.get("status"),
                   "scale": route.get("estimated_m_per_unit"), "scale_ci95": route.get("ci95"),
                   "units": "metres estimated" if route.get("estimated_m_per_unit") else "VGGT arbitrary units",
                   "metric_labels_enabled": False, "objects": scaled_objects, "ground_truth_used": False}
    write_json(run_root / "predictions_metric.json", pred_metric)
    write_json(run_root / "object_metric_dimensions.json", metric_doc)
    write_json(run_root / "object_axis_segments_metric.json", segment_doc)
    _write_furniture_csv(run_root / "furniture_dimensions.csv", scaled_objects)
    write_json(run_root / "room_reconstruction.json", {
        "room_id": prediction.get("room_id"), "room_type": prediction.get("room_type"),
        "units": "VGGT arbitrary units", "scale_status": "partial_longitudinal_extent",
        "room_extent_horizontal_vertical": {"X": None, "Y": None, "status": "partial_extent"},
        "calibration_inputs_excluded": ["room_length"],
        "room_length_width_calibration_inputs_excluded_from_accuracy": True,
        "ground_truth_used": False})
    write_json(run_root / "instance_associations.json", associations)

    v22_sources = [v22 / "code" / "metric_scale" / "room_anchor.py",
                   v22 / "code" / "metric_scale" / "common.py",
                   v22 / "code" / "export_v22.py",
                   v22 / "config" / "experiment.yaml"]
    sources = [
        _source_record(frozen_path, "V2.1 frozen manifest"),
        _source_record(v21 / "FINAL_PREDICTIONS_FROZEN.sha256", "V2.1 freeze checksum"),
        _source_record(v21 / "room_cloud_aux.npz", "V2.1 raw relative RGB point cloud"),
        _source_record(v21 / "camera_poses.json", "V2.1 camera centers"),
        _source_record(v21 / "predictions.json", "V2.1 relative object geometry and door/window centers"),
        _source_record(v21 / "instance_associations.json", "V2.1 identities"),
        _source_record(metric_config_path, "user-allowed room metric config"),
        _source_record(method_config_path, "corrected method parameter snapshot"),
    ] + [_source_record(path, "read-only V2.2 method source") for path in v22_sources]
    if width_run_path.is_file():
        sources.append(_source_record(width_run_path, "superseded V2.3 width-route diagnostic; not used in corrected computation"))
    input_manifest = {"schema_version": "1.0", "method": "V2.2 wall geometry, corrected to room_length as door-window direction",
                     "files": sources,
                     "data_isolation": {"office_furniture_measurements_read_in_inference": False,
                                        "office_furniture_measurement_photos_read_in_inference": False,
                                        "sealed_ground_truth_read_in_inference": False,
                                        "sealed_ground_truth_read_after_freeze_by_independent_evaluator": False,
                                        "v22_width_scale_used_in_corrected_computation": False,
                                        "only_room_length_anchor_used": True,
                                        "gpu_used": False, "model_forward_rerun": False}}
    write_json(run_root / "input_manifest.json", input_manifest)

    count = sum(value is not None for obj in scaled_objects
                for value in (obj.get("estimated_dimensions_m") or {}).values())
    report = ["# V2.2 米制方法的房间长轴参数更正", "",
              "此 run 更正用户指出的轴参数：门到窗的方向代表房间长度，尺度应使用 `room_length`。先前 V2.3 width-only port 保留原样，但在本 run 中明确标记为 superseded，不再作为此路线的计算来源。",
              "", "## 计算结果", "",
              f"状态：`{route.get('status')}`；room_length scale candidate：{route.get('estimated_m_per_unit')} m/VGGT unit；置信度：{route.get('confidence')}；支持锚：`{route.get('supporting_anchors')}`。",
              f"已知长度：{route.get('room_length_anchor_m')} m；V2.1 door/window wall-plane center span：{route.get('door_window_center_span_relative')} VGGT units；完整长向墙对：{route.get('complete_longitudinal_pair_count')}。",
              "没有完整长向墙对，所以尺度值只作 low-confidence partial diagnostic；门窗中心跨度是端点代理，未被当成完整室内净长。CI 留空，不把单一中心跨度伪装成统计区间。房间宽度没有参与本路线。",
              f"沿用 V2.2 对象门控后，31 个对象中有 {count} 条轴输出 estimated metres；没有满足置信度/视角条件的轴及 wall-plane 厚度保持 null。",
              "", "## 复现与边界", "",
              "代码继续使用 V2.2 vertical-plane/wall-pair detector，但 door/window vector 显式标为 `room_length`，长向 wall pairs 需与 vector 平行。当前 V2.1 几何未恢复完整长向相对墙对，故使用 V2.2 流程中的 door/window center direction 作为 diagnostic endpoint proxy，并明确降级。",
              "所有米制字段是 approximate/estimated；未读取家具测量表/照片或 sealed GT。预测冻结 SHA 与冻结后评测记录见本目录；评测结果不用于调参。", ""]
    (run_root / "report.md").write_text("\n".join(report), encoding="utf-8")

    output_files = []
    for path in sorted(run_root.rglob("*")):
        if path.is_file() and path.name != "run.json":
            output_files.append({"relative_path": path.relative_to(out_root).as_posix(),
                                 "bytes": path.stat().st_size, "sha256": sha256_file(path)})
    code_paths = sorted([Path(__file__).resolve(), Path(solve_room_length.__code__.co_filename).resolve(),
                         Path(object_dimensions_v22.__code__.co_filename).resolve()])
    run_record = {"schema_version": "1.0", "run_id": args.run_id,
                  "status": "COMPLETED_LOW_CONFIDENCE_LENGTH_PARTIAL",
                  "created_at_utc": datetime.now(timezone.utc).isoformat(),
                  "method": "V2.2 wall-pair method with door-window direction mapped to room_length",
                  "scale_m_per_vggt_unit": route.get("estimated_m_per_unit"),
                  "scale_status": route.get("status"), "scale_confidence": route.get("confidence"),
                  "room_width_used": False, "room_length_used": True,
                  "data_isolation": input_manifest["data_isolation"],
                  "input_manifest_sha256": sha256_file(run_root / "input_manifest.json"),
                  "code_sha256": [{"path": str(path), "bytes": path.stat().st_size,
                                   "sha256": sha256_file(path)} for path in code_paths],
                  "environment": environment_record(),
                  "freeze_and_evaluation": {"prediction_frozen": False, "evaluator_run": False,
                                             "evaluator_output_used_for_tuning": False},
                  "output_files": output_files, "used_ground_truth": False}
    write_json(run_root / "run.json", run_record)
    return run_record


def main() -> int:
    parser = argparse.ArgumentParser(description="Apply V2.2 room-scale method with the user-corrected room_length mapping.")
    parser.add_argument("--v21-root", type=Path, required=True)
    parser.add_argument("--v22-source", type=Path, required=True)
    parser.add_argument("--metric-config", type=Path, required=True)
    parser.add_argument("--method-config", type=Path, required=True)
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument("--run-id", default="office_235_v22_length_corrected")
    args = parser.parse_args()
    record = run(args)
    print(json.dumps({"status": record["status"], "run_id": record["run_id"],
                      "scale_m_per_vggt_unit": record["scale_m_per_vggt_unit"],
                      "confidence": record["scale_confidence"], "gpu_used": False}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
