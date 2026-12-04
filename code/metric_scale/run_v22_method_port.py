from __future__ import annotations

import argparse
import csv
import copy
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from metric_scale.common import environment_record, read_json, sha256_file, write_json
from metric_scale.v22_object_scale import object_dimensions_v22
from metric_scale import v22_room_anchor


def _hash_record(path: Path, role: str) -> dict[str, Any]:
    return {"path": str(path.resolve()), "role": role,
            "bytes": path.stat().st_size, "sha256": sha256_file(path)}


def _write_csv(path: Path, objects: list[dict[str, Any]]) -> None:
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


def _axis_vec(value: Any) -> list[float] | None:
    if not isinstance(value, list) or len(value) not in (2, 3):
        return None
    v = [float(x) for x in value]
    if len(v) == 2:
        v.append(0.0)
    norm = float(np.linalg.norm(v))
    if not math.isfinite(norm) or norm < 1e-8:
        return None
    return [x / norm for x in v]


def _object_metric_document(prediction: dict[str, Any], scaled_objects: list[dict[str, Any]],
                            route: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    records = []
    segments = []
    for source, scaled in zip(prediction.get("objects", []), scaled_objects):
        relative: dict[str, Any] = {}
        estimated: dict[str, float | None] = {}
        intervals: dict[str, Any] = {}
        uncertainty: dict[str, Any] = {}
        object_segments = []
        for axis in "LWH":
            original_dim = (source.get("dimensions") or {}).get(axis) or {}
            converted_dim = (scaled.get("dimensions") or {}).get(axis) or {}
            relative_value = converted_dim.get("observed_extent_relative")
            if relative_value is None:
                relative_value = (source.get("observed_extent") or {}).get(axis)
            value_m = converted_dim.get("value")
            relative[axis] = {"value": relative_value, "unit": "VGGT units",
                              "confidence": original_dim.get("confidence"),
                              "uncertainty": original_dim.get("uncertainty"),
                              "identifiability": original_dim.get("identifiability", "relative_or_unobservable")}
            estimated[axis] = value_m
            intervals[axis] = converted_dim.get("estimated_m_interval")
            uncertainty[axis] = {"relative_geometry_reported": original_dim.get("uncertainty"),
                                 "metric_interval": intervals[axis],
                                 "kind": "V2.2 scale/observability sensitivity; not empirical GT coverage"}
        center = source.get("center")
        local_axes = source.get("local_axes") or {}
        if isinstance(center, list) and len(center) == 3:
            center = [float(x) for x in center]
            for axis in "LWH":
                rel = relative[axis]["value"]
                vec = _axis_vec(local_axes.get(axis))
                if rel is None or vec is None:
                    continue
                p0 = [center[j] - 0.5 * float(rel) * vec[j] for j in range(3)]
                p1 = [center[j] + 0.5 * float(rel) * vec[j] for j in range(3)]
                metric_line = None
                if estimated[axis] is not None and route.get("estimated_m_per_unit") is not None:
                    s = float(route["estimated_m_per_unit"])
                    metric_line = [[s * x for x in p0], [s * x for x in p1]]
                line = {"physical_object_id": source.get("physical_object_id"), "axis": axis,
                        "relative_length_vggt_units": rel, "relative_endpoints_vggt_units": [p0, p1],
                        "estimated_length_m": estimated[axis], "estimated_endpoints_m": metric_line,
                        "scale_source": route.get("status"),
                        "geometry_gate_passed": estimated[axis] is not None}
                object_segments.append(line)
                segments.append(line)
        any_estimate = any(value is not None for value in estimated.values())
        record = {"physical_object_id": source.get("physical_object_id"),
                  "category": source.get("category"), "name": source.get("name"),
                  "relative_dimensions": relative,
                  "estimated_dimensions_m": estimated,
                  "estimated_dimensions_interval95_m": intervals,
                  "uncertainty": uncertainty,
                  "scale_source": route.get("status"),
                  "scale_confidence": route.get("confidence", "unavailable"),
                  "status": "approximate_estimated_not_measured" if any_estimate else "relative_or_unobservable",
                  "identifiability": "room_width_prior_supported_low_confidence" if any_estimate else "not_identifiable_axis_unobserved",
                  "supporting_anchors": route.get("supporting_anchors", []),
                  "geometry_model": source.get("geometry_model"),
                  "observed_views": source.get("observed_views"),
                  "surface_completeness": source.get("surface_completeness"),
                  "axis_segments": object_segments,
                  "used_ground_truth": False}
        records.append(record)
    metric_doc = {"schema_version": "1.0", "method": "V2.2 room-width wall-pair metric conversion",
                  "scale_m_per_vggt_unit": route.get("estimated_m_per_unit"),
                  "scale_ci95": route.get("ci95"), "scale_ci95_kind": route.get("ci95_kind"),
                  "scale_confidence": route.get("confidence"), "metric_labels_enabled": False,
                  "status": route.get("status"), "objects": records, "used_ground_truth": False}
    segment_doc = {"schema_version": "1.0", "coordinate_frame": "V2.1 R01; X/Y horizontal, Z up",
                   "units": "VGGT units and approximate metres", "segments": segments,
                   "used_ground_truth": False}
    return metric_doc, segment_doc


def run(args: argparse.Namespace) -> dict[str, Any]:
    v21 = args.v21_root.resolve()
    metric_config_path = args.metric_config.resolve()
    method_config_path = args.method_config.resolve()
    v22_source = args.v22_source.resolve()
    out_root = args.out_root.resolve()
    run_root = out_root / "runs" / args.run_id
    if run_root.exists():
        raise FileExistsError(f"run already exists; refusing to overwrite: {run_root}")
    run_root.mkdir(parents=True, exist_ok=False)

    required_v21 = ["FINAL_PREDICTIONS_FROZEN.json", "FINAL_PREDICTIONS_FROZEN.sha256",
                    "predictions.json", "instance_associations.json", "camera_poses.json",
                    "room_cloud_aux.npz"]
    for name in required_v21:
        if not (v21 / name).is_file():
            raise FileNotFoundError(v21 / name)
    v21_frozen_path = v21 / "FINAL_PREDICTIONS_FROZEN.json"
    v21_expected = (v21 / "FINAL_PREDICTIONS_FROZEN.sha256").read_text(encoding="ascii").split()[0]
    if sha256_file(v21_frozen_path) != v21_expected:
        raise RuntimeError("V2.1 prediction freeze checksum does not verify")

    import yaml
    method_config = yaml.safe_load(method_config_path.read_text(encoding="utf-8")) or {}
    metric_config = yaml.safe_load(metric_config_path.read_text(encoding="utf-8")) or {}
    if not metric_config.get("data_isolation", {}).get("allow_explicit_room_length_and_width_as_calibration_anchors"):
        raise ValueError("the allowed metric anchor config does not authorize room anchors")
    source_code = {
        "room_anchor.py": v22_source / "code" / "metric_scale" / "room_anchor.py",
        "common.py": v22_source / "code" / "metric_scale" / "common.py",
        "export_v22.py": v22_source / "code" / "export_v22.py",
        "experiment.yaml": v22_source / "config" / "experiment.yaml",
        "reference_scale_route_A_office.json": v22_source / "runs" / "office_015" / "scale_route_A_office.json",
    }
    for path in source_code.values():
        if not path.is_file():
            raise FileNotFoundError(path)

    cloud = np.load(v21 / "room_cloud_aux.npz", allow_pickle=False)
    points = np.asarray(cloud["xyz"], dtype=np.float64)
    camera_doc = read_json(v21 / "camera_poses.json")
    cameras = np.asarray([row["camera_center_room"] for row in camera_doc.get("poses", [])], dtype=np.float64)
    prediction = read_json(v21 / "predictions.json")
    associations = read_json(v21 / "instance_associations.json")
    anchor_result, planes = v22_room_anchor.solve(
        points, cameras, metric_config,
        method_config["room_wall"],
        boot=int(method_config["bootstrap"]),
        seed=int(method_config["seed"]),
        objects=prediction.get("objects", []))
    reference_scale = read_json(source_code["reference_scale_route_A_office.json"])
    recomputed = anchor_result.get("estimated_m_per_unit")
    reference = reference_scale.get("estimated_m_per_unit")
    route = {**anchor_result,
             "route": "V2.2_room_width_wall_pair_method_ported_to_V2.3",
             "units": "metres per VGGT unit",
             "metric_labels_enabled": False,
             "measurement_input_config": str(metric_config_path),
             "room_width_anchor_m": metric_config["room_anchors"]["dimensions"]["room_width"]["value_m"],
             "room_length_used_for_scale": bool(anchor_result.get("supporting_anchors") == ["room_length"]),
             "V2_2_method_source_sha256": {name: sha256_file(path) for name, path in source_code.items()},
             "method_parameter_source_sha256": sha256_file(method_config_path),
             "recomputed_vs_saved_V2_2_reference": {"saved_reference_scale_m_per_unit": reference,
                                                       "recomputed_scale_m_per_unit": recomputed,
                                                       "absolute_difference": (abs(float(recomputed) - float(reference))
                                                                              if recomputed is not None and reference is not None else None),
                                                       "reference_used_to_compute_scale": False},
             "input_geometry_point_count": int(len(points)),
             "camera_count": int(len(cameras)),
             "ground_truth_used": False}
    write_json(run_root / "scale_route_A_office_v22_method.json", route)

    scaled_objects = [object_dimensions_v22(obj, route, rotation=np.eye(3))
                      for obj in prediction.get("objects", [])]
    metric_doc, segment_doc = _object_metric_document(prediction, scaled_objects, route)
    pred_metric = {**prediction,
                   "protocol_id": "v22_room_width_calibrated_method_port",
                   "scale_status": route.get("status"),
                   "scale": route.get("estimated_m_per_unit"),
                   "scale_ci95": route.get("ci95"),
                   "units": "metres estimated" if route.get("estimated_m_per_unit") else "VGGT arbitrary units",
                   "metric_labels_enabled": False,
                   "objects": scaled_objects,
                   "ground_truth_used": False}
    write_json(run_root / "predictions_metric.json", pred_metric)
    write_json(run_root / "object_metric_dimensions.json", metric_doc)
    write_json(run_root / "object_axis_segments_metric.json", segment_doc)
    _write_csv(run_root / "furniture_dimensions.csv", scaled_objects)
    room_eval = {"room_id": prediction.get("room_id"), "room_type": prediction.get("room_type"),
                 "units": "VGGT arbitrary units", "scale_status": "partial_longitudinal_extent",
                 "room_extent_horizontal_vertical": {"X": None, "Y": None, "status": "partial_extent"},
                 "calibration_inputs_excluded": ["room_width"],
                 "room_length_width_calibration_inputs_excluded_from_accuracy": True,
                 "ground_truth_used": False}
    write_json(run_root / "room_reconstruction.json", room_eval)
    write_json(run_root / "instance_associations.json", associations)

    source_files = [
        _hash_record(v21_frozen_path, "V2.1 frozen prediction manifest"),
        _hash_record(v21 / "FINAL_PREDICTIONS_FROZEN.sha256", "V2.1 frozen checksum file"),
        _hash_record(v21 / "room_cloud_aux.npz", "V2.1 frozen relative RGB point cloud"),
        _hash_record(v21 / "camera_poses.json", "V2.1 camera centers in R01 frame"),
        _hash_record(v21 / "predictions.json", "V2.1 relative object geometry"),
        _hash_record(v21 / "instance_associations.json", "V2.1 existing object identity and visibility"),
        _hash_record(metric_config_path, "allowed room anchor config"),
        _hash_record(method_config_path, "V2.2 method parameter snapshot"),
    ] + [_hash_record(path, f"V2.2 method source/reference: {name}") for name, path in source_code.items()]
    input_manifest = {"schema_version": "1.0", "method": "V2.2 room-width wall-pair meter conversion, recalculated on V2.1 frozen inputs",
                     "files": source_files,
                     "data_isolation": {"office_furniture_measurements_read": False,
                                        "office_furniture_measurement_photos_read": False,
                                        "sealed_ground_truth_read_in_inference": False,
                                        "V2_2_prediction_values_used_as_inputs": False,
                                        "V2_2_saved_scale_reference_used_for_prediction": False,
                                        "allowed_room_width_read_only_from_metric_anchor_config": True,
                                        "gpu_used": False, "model_forward_rerun": False}}
    write_json(run_root / "input_manifest.json", input_manifest)

    estimate_count = sum(v is not None for row in scaled_objects for v in row.get("estimated_dimensions_m", {}).values())
    route_report = [
        "# V2.2 米制计算方法移植到 OfficeBlind V2.3", "",
        "本 run 只移植 V2.2 的房间墙面配对 / 门窗方向判定 / 房间宽度换算和对象尺寸门控。V2.2 saved scale 只用于结果复现对比，不作为本次计算输入。",
        "", "## 复算结果", "",
        f"状态：`{route.get('status')}`；尺度：{route.get('estimated_m_per_unit')} m/VGGT unit；区间：{route.get('ci95')}；置信度：{route.get('confidence')}。",
        f"采用锚：`{route.get('supporting_anchors')}`；房间长度状态：`{route.get('length_status')}`。V2.2 保存值为 {reference}，本次在 V2.1 输入重算差值为 {route['recomputed_vs_saved_V2_2_reference']['absolute_difference']}。",
        f"原始点云 {len(points)} 点，{len(cameras)} 个相机；观测平面 {len(route.get('vertical_planes', []))} 个、墙面对 {len(route.get('wall_pairs', []))} 对。输出 {len(scaled_objects)} 个对象，其中 {estimate_count} 个轴通过 V2.2 原始置信度/视角/平面厚度门控。",
        "", "## 米制转换规则", "",
        "1. 在 V2.1 未缩放 room_cloud_aux 点云中，以 V2.2 配置阈值 RANSAC 拟合近竖直平面，并用地面见证点、相机夹持比例、墙面重叠和高度支持筛选墙对。",
        "2. 用 `door` 到 `window` 的 V2.1 三维中心方向识别横向墙对；只在至少两个完整横向墙对且门窗各有至少 3 个观测时，用 `room_width_m / selected_width_extent_vggt` 求 `m/VGGT unit`。本例长度方向仍 partial，不用于尺度拟合。",
        "3. CI 沿用 V2.2 对备选横向墙对尺度范围乘以 `exp(±0.12)` 的几何敏感度包络；它不是经验覆盖率 95% CI。未知尺量不确定度仍为 null，confidence 保持 low。",
        "4. 对象尺寸沿用 V2.2 门控：置信度至少 0.50、至少 2 个观测视角、relative extent 存在；wall-plane 的 W 轴弃权。保留 `m estimated`，不标为实测。",
        "", "## 数据边界", "",
        "计算输入为 V2.1 冻结点云/相机/对象几何、显式允许的 metric_anchor_config.yaml 和 V2.2 方法参数。未读取家具软尺数据、测量照片或 sealed GT；未重跑任何模型或 GPU。详情见 input_manifest.json。", ""]
    (run_root / "report.md").write_text("\n".join(route_report), encoding="utf-8")

    out_files = []
    for path in sorted(run_root.rglob("*")):
        if path.is_file() and path.name != "run.json":
            out_files.append({"relative_path": path.relative_to(out_root).as_posix(),
                              "bytes": path.stat().st_size, "sha256": sha256_file(path)})
    source_code_files = [Path(__file__).resolve(), Path(v22_room_anchor.__file__).resolve(),
                         Path(object_dimensions_v22.__code__.co_filename).resolve()]
    # Keep a stable unique code list for the audit record.
    code_hashes = []
    seen = set()
    for path in source_code_files:
        if str(path) in seen:
            continue
        seen.add(str(path))
        code_hashes.append({"path": str(path), "bytes": path.stat().st_size, "sha256": sha256_file(path)})
    run_record = {"schema_version": "1.0", "run_id": args.run_id,
                  "status": "COMPLETED_V22_METHOD_PORT_LOW_CONFIDENCE_PARTIAL_LENGTH",
                  "created_at_utc": datetime.now(timezone.utc).isoformat(),
                  "method_source": "OfficeBlind_V2.2 code/metric_scale/room_anchor.py + object_dimensions in export_v22.py",
                  "case_id": metric_config.get("case_id"),
                  "metric_labels_enabled": False,
                  "scale_m_per_vggt_unit": route.get("estimated_m_per_unit"),
                  "scale_ci95": route.get("ci95"), "scale_confidence": route.get("confidence"),
                  "seed": method_config.get("seed"), "bootstrap": method_config.get("bootstrap"),
                  "data_isolation": input_manifest["data_isolation"],
                  "code_sha256": code_hashes,
                  "input_manifest_sha256": sha256_file(run_root / "input_manifest.json"),
                  "freeze_and_evaluation": {"prediction_frozen": False, "evaluator_run": False,
                                             "evaluator_output_used_for_tuning": False},
                  "environment": environment_record(), "output_files": out_files,
                  "used_ground_truth": False}
    write_json(run_root / "run.json", run_record)
    return run_record


def main() -> int:
    parser = argparse.ArgumentParser(description="Recompute the V2.2 room-width metric method on frozen V2.1 geometry.")
    parser.add_argument("--v21-root", type=Path, required=True)
    parser.add_argument("--metric-config", type=Path, required=True)
    parser.add_argument("--method-config", type=Path, required=True)
    parser.add_argument("--v22-source", type=Path, required=True)
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument("--run-id", default="office_235_v22_method_port")
    args = parser.parse_args()
    result = run(args)
    print(json.dumps({"status": result["status"], "run_id": result["run_id"],
                      "estimated_m_per_unit": result["scale_m_per_vggt_unit"],
                      "confidence": result["scale_confidence"], "gpu_used": False}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
