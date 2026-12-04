from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
FORBIDDEN_MARKERS = ("sealed", "ground_truth", "groundtruth", "evaluator", "软尺", "测量", "封存")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _safe_source(root: Path, rel: str) -> Path:
    if any(mark in rel.lower() for mark in FORBIDDEN_MARKERS):
        raise RuntimeError(f"refusing restricted path in batch catalog: {rel}")
    path = (root / rel).resolve()
    if root.resolve() not in path.parents or not path.is_file():
        raise FileNotFoundError(f"catalog input missing or outside dataset root: {rel}")
    return path


def _timestamp_seconds(path: Path) -> float:
    try:
        return float(path.stem.rsplit("_", 1)[1])
    except (IndexError, ValueError) as exc:
        raise ValueError(f"video frame name must end in a numeric timestamp: {path.name}") from exc


def prepare(dataset_root: Path, catalog_path: Path, output_root: Path) -> dict[str, Any]:
    dataset_root = dataset_root.resolve()
    output_root = output_root.resolve()
    if (output_root / "cases").exists() or (output_root / "floorplans").exists():
        raise FileExistsError(f"refusing to overwrite previously staged cases: {output_root}")
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    cases = catalog.get("cases", [])
    if not cases:
        raise ValueError("room catalog contains no photo/video cases")

    planned: set[Path] = set()
    plan_sources: dict[str, Path] = {}
    for floorplan in catalog.get("floorplans", []):
        p = _safe_source(dataset_root, floorplan["source_path"])
        plan_sources[floorplan["floorplan_id"]] = p
        planned.add(p)
    resolved_cases = []
    for case in cases:
        static_sources = [_safe_source(dataset_root, x) for x in case.get("static_paths", [])]
        video_sources: list[Path] = []
        video_dir = case.get("video_folder")
        if video_dir:
            folder = (dataset_root / video_dir).resolve()
            if dataset_root not in folder.parents or not folder.is_dir():
                raise FileNotFoundError(f"video-frame directory missing or outside dataset root: {video_dir}")
            video_sources = sorted(folder.glob(case.get("video_glob", "*.png")), key=_timestamp_seconds)
            if not video_sources:
                raise FileNotFoundError(f"no video frames matched {video_dir}/{case.get('video_glob')}")
            if any(any(mark in p.name.lower() for mark in FORBIDDEN_MARKERS) for p in video_sources):
                raise RuntimeError("restricted marker found in video-frame name")
            planned.update(video_sources)
        planned.update(static_sources)
        resolved_cases.append((case, static_sources, video_sources))

    dataset_images = {p.resolve() for p in dataset_root.rglob("*")
                      if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
                      and not any(mark in p.as_posix().lower() for mark in FORBIDDEN_MARKERS)}
    if planned != dataset_images:
        missing = sorted(str(p.relative_to(dataset_root)) for p in dataset_images - planned)
        extra = sorted(str(p) for p in planned - dataset_images)
        raise RuntimeError(f"catalog coverage mismatch; unassigned={missing[:20]}, non-image={extra[:20]}")

    output_root.mkdir(parents=True, exist_ok=True)
    v25_root = Path(__file__).resolve().parents[2]
    shared_config_dir = output_root / "config" / "metric_scale_v25"
    shared_config_dir.mkdir(parents=True, exist_ok=True)
    for name in ("room_wall_method.yaml", "room_length_method.yaml"):
        source = v25_root / "config" / "metric_scale_v25" / name
        if not source.is_file():
            raise FileNotFoundError(source)
        shutil.copy2(source, shared_config_dir / name)
    floorplan_dir = output_root / "floorplans"
    floorplan_dir.mkdir(parents=True, exist_ok=False)
    floorplan_records = []
    for fp_id, src in sorted(plan_sources.items()):
        dst = floorplan_dir / f"{fp_id}{src.suffix.lower()}"
        shutil.copy2(src, dst)
        floorplan_records.append({"floorplan_id": fp_id, "local_path": dst.relative_to(output_root).as_posix(),
                                 "source_relative_path": src.relative_to(dataset_root).as_posix(),
                                 "bytes": dst.stat().st_size, "sha256": sha256(dst)})

    case_records = []
    cases_root = output_root / "cases"
    cases_root.mkdir(parents=True, exist_ok=False)
    floorplan_by_id = {x["floorplan_id"]: x for x in catalog.get("floorplans", [])}
    for case, static_sources, video_sources in resolved_cases:
        case_root = cases_root / case["case_id"]
        if case_root.exists():
            raise FileExistsError(case_root)
        blind = case_root / "blind_input"
        static_dir = blind / "static_images"
        video_dir = blind / "keyframes"
        norm_dir = blind / "normalized_images"
        static_dir.mkdir(parents=True)
        video_dir.mkdir(parents=True)
        norm_dir.mkdir(parents=True)
        rows = []

        for src in static_sources:
            raw = static_dir / src.name
            shutil.copy2(src, raw)
            observation_id = f"still:{src.stem}"
            normalized_name = observation_id.replace(":", "_") + ".jpg"
            normalized = norm_dir / normalized_name
            with Image.open(raw) as im:
                original = ImageOps.exif_transpose(im).convert("RGB")
                width, height = original.size
                original.save(normalized, quality=96, subsampling=0)
                exif = im.getexif()
                info = {"camera_make": exif.get(271), "camera_model": exif.get(272),
                        "datetime_original": exif.get(36867) or exif.get(306),
                        "exif_orientation": exif.get(274), "focal_length_mm": exif.get(37386),
                        "gps_present_ignored": bool(exif.get(34853))}
            rows.append({"observation_id": observation_id, "original_path": f"static_images/{raw.name}",
                         "normalized_path": f"normalized_images/{normalized_name}", "source_kind": "static_photo",
                         "source_video": "", "frame_index": "", "timestamp_ms": "",
                         "width_px": width, "height_px": height, **info,
                         "source_sha256": sha256(raw), "normalized_sha256": sha256(normalized)})

        video_id = case.get("source_video_id", "")
        start_seconds = _timestamp_seconds(video_sources[0]) if video_sources else 0.0
        keyframes = []
        for index, src in enumerate(video_sources):
            raw = video_dir / src.name
            shutil.copy2(src, raw)
            seconds = _timestamp_seconds(src)
            observation_id = f"vid:{video_id}:f{index:06d}"
            normalized_name = observation_id.replace(":", "_") + ".jpg"
            normalized = norm_dir / normalized_name
            with Image.open(raw) as im:
                original = ImageOps.exif_transpose(im).convert("RGB")
                width, height = original.size
                original.save(normalized, quality=96, subsampling=0)
            row = {"observation_id": observation_id, "original_path": f"keyframes/{raw.name}",
                   "normalized_path": f"normalized_images/{normalized_name}", "source_kind": "video_keyframe",
                   "source_video": video_id, "frame_index": index,
                   "timestamp_ms": round((seconds - start_seconds) * 1000.0, 3),
                   "source_timestamp_seconds": seconds, "width_px": width, "height_px": height,
                   "camera_make": None, "camera_model": None, "datetime_original": None,
                   "exif_orientation": None, "focal_length_mm": None, "gps_present_ignored": False,
                   "source_sha256": sha256(raw), "normalized_sha256": sha256(normalized)}
            rows.append(row)
            keyframes.append({"keyframe_path": raw.name, "observation_id": observation_id,
                              "source_video": video_id, "frame_index": index,
                              "timestamp_ms": row["timestamp_ms"]})

        if not rows:
            raise RuntimeError(f"case has no photo/video images: {case['case_id']}")
        columns = list(rows[0].keys())
        image_list = case_root / "inference_image_list.csv"
        with image_list.open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        keyframe_manifest = {"case_id": case["case_id"], "source_video": video_id,
                             "keyframes": keyframes, "n_keyframes": len(keyframes)}
        (case_root / "keyframe_manifest.json").write_text(
            json.dumps(keyframe_manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        isolation = {"case_id": case["case_id"], "boundary": "listed original room photos/video frames only",
                     "ground_truth_used": False, "sealed_ground_truth_mounted": False,
                     "furniture_measurement_values_read": False,
                     "furniture_measurement_photos_read": False,
                     "dataset_room_anchor_config_used": False,
                     "plan_anchor_status": case.get("anchor_status"),
                     "n_photo_views": len(static_sources), "n_video_frames": len(video_sources),
                     "n_inference_images": len(rows),
                     "files": [{"observation_id": r["observation_id"],
                                "original_path": r["original_path"],
                                "normalized_path": r["normalized_path"],
                                "source_sha256": r["source_sha256"],
                                "normalized_sha256": r["normalized_sha256"]} for r in rows]}
        manifest_path = case_root / "blind_input_manifest.json"
        manifest_path.write_text(json.dumps(isolation, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        (case_root / "blind_input_manifest.sha256").write_text(
            f"{sha256(manifest_path)}  blind_input_manifest.json\n", encoding="ascii")
        config = (f"version: 2.5\ncase_id: {case['case_id']}\nroom_id: {case['case_id']}\n"
                  f"room_type: {case['room_type']}\nscope: single_room_blind_reconstruction\n"
                  "seed: 42\nsealed_ground_truth_mounted: false\nground_truth_used_for_inference: false\n"
                  f"floorplan_id: {case.get('floorplan_id') or 'null'}\n"
                  f"metric_anchor_status: {case.get('anchor_status')}\n"
                  "furniture_measurements_used: false\n")
        (case_root / "inference_config.yaml").write_text(config, encoding="utf-8")
        anchor_config_path = None
        if case.get("room_length_m") is not None and case.get("room_width_m") is not None:
            plan = floorplan_by_id[case["floorplan_id"]]
            anchor_source = next((a for a in plan.get("anchors", [])
                                  if a.get("room_type") == case["room_type"]
                                  and a.get("room_length_m") == case["room_length_m"]
                                  and a.get("room_width_m") == case["room_width_m"]), None)
            if anchor_source is None:
                raise RuntimeError(f"dimension anchor not found in plan catalog for {case['case_id']}")
            dim_sources = anchor_source.get("dimension_labels_mm", [])
            source_note = f"floorplans/{plan['floorplan_id']}.jpg; visible dimension-line labels {dim_sources} mm"
            if anchor_source.get("dimension_derivation"):
                source_note += "; " + anchor_source["dimension_derivation"]
            anchor_doc = {
                "schema_version": "1.0", "project": "GeoFactor_OfficeBlind_V2.5_test_dataset_batch",
                "case_id": case["case_id"], "units": "m",
                "coordinate_frame": {"name": case["case_id"], "axes": {
                    "x": {"dimension_key": "room_length", "positive_direction": "longer explicitly dimensioned room axis"},
                    "y": {"dimension_key": "room_width", "positive_direction": "perpendicular explicitly dimensioned room axis"},
                    "z": {"positive_direction": "from floor toward ceiling"}},
                    "axis_mapping_source": "plan room dimension labels; horizontal axis exchange is permitted by the robust room-anchor solver"},
                "room_anchors": {"enabled": True, "dimensions": {
                    "room_length": {"value_m": float(case["room_length_m"]), "axis": "x",
                                    "measurement_uncertainty_m": None, "source": source_note,
                                    "use_for_scale_calibration": True, "use_as_independent_test_target": False},
                    "room_width": {"value_m": float(case["room_width_m"]), "axis": "y",
                                   "measurement_uncertainty_m": None, "source": source_note,
                                   "use_for_scale_calibration": True, "use_as_independent_test_target": False}},
                    "fitting": {"model": "single_global_isotropic_scale", "allow_horizontal_axis_swap": True,
                                "loss": "huber", "measurement_uncertainty_policy": "unknown; preserved as null"}},
                "floorplan": {"floorplan_id": case["floorplan_id"],
                              "source_relative_path": plan["source_path"],
                              "anchor_status": anchor_source["anchor_status"],
                              "extraction_method": plan["extraction_method"],
                              "cross_check_area_m2_not_used_for_scale": anchor_source.get("cross_check_area_m2")},
                "data_isolation": {"office_furniture_measurements_used": False,
                                   "office_furniture_measurement_photos_used": False,
                                   "sealed_ground_truth_used": False,
                                   "room_dimensions_used_as_independent_test_targets": False,
                                   "area_used_to_infer_room_dimensions": False}}
            cfg_dir = case_root / "config" / "metric_scale_v25"
            cfg_dir.mkdir(parents=True, exist_ok=False)
            anchor_config_path = cfg_dir / "room_anchors.yaml"
            import yaml
            anchor_config_path.write_text(yaml.safe_dump(anchor_doc, allow_unicode=True, sort_keys=False), encoding="utf-8")
        case_manifest = {**case, "n_static_photos": len(static_sources), "n_video_frames": len(video_sources),
                         "n_inference_images": len(rows), "plan_anchor_config":
                         (str(anchor_config_path.relative_to(case_root).as_posix()) if anchor_config_path else None),
                         "inference_image_list_sha256": sha256(image_list),
                         "blind_input_manifest_sha256": sha256(manifest_path)}
        (case_root / "case_manifest.json").write_text(
            json.dumps(case_manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        case_record = {**case, "case_root": case_root.relative_to(output_root).as_posix(),
                       "n_static_photos": len(static_sources), "n_video_frames": len(video_sources),
                       "n_inference_images": len(rows),
                       "inference_image_list_sha256": sha256(image_list),
                       "blind_input_manifest_sha256": sha256(manifest_path),
                       "anchor_config": (anchor_config_path.relative_to(output_root).as_posix()
                                         if anchor_config_path else None)}
        case_records.append(case_record)

    result = {"schema_version": "1.0", "project": "OfficeBlind_V2.5 test-dataset batch",
              "catalog_sha256": sha256(catalog_path), "dataset_root": str(dataset_root),
              "n_cases": len(case_records), "n_floorplans": len(floorplan_records),
              "n_inference_images": sum(x["n_inference_images"] for x in case_records),
              "n_floorplan_images": len(floorplan_records), "cases": case_records,
              "floorplans": floorplan_records,
              "excluded_inputs": ["*.md listing metadata", "dataset root metric_anchor_config.yaml",
                                  ".DS_Store", "any sealed/ground-truth/evaluator/measurement path"]}
    (output_root / "batch_inventory_manifest.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output_root / "batch_inventory_manifest.sha256").write_text(
        f"{sha256(output_root / 'batch_inventory_manifest.json')}  batch_inventory_manifest.json\n",
        encoding="ascii")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage the V2.5 room-isolated input cases without model inference.")
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = prepare(args.dataset_root, args.catalog, args.out)
    print(json.dumps({"cases": result["n_cases"], "inference_images": result["n_inference_images"],
                      "floorplan_images": result["n_floorplan_images"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
