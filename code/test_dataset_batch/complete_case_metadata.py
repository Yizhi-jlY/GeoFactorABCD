from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path

import yaml


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def complete(catalog_path: Path, batch_root: Path, v25_root: Path) -> dict:
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    batch_manifest_path = batch_root / "batch_inventory_manifest.json"
    batch_manifest = json.loads(batch_manifest_path.read_text(encoding="utf-8"))
    shared = batch_root / "config" / "metric_scale_v25"
    shared.mkdir(parents=True, exist_ok=True)
    for name in ("room_wall_method.yaml", "room_length_method.yaml"):
        src = v25_root / "config" / "metric_scale_v25" / name
        dst = shared / name
        if not src.is_file():
            raise FileNotFoundError(src)
        if not dst.exists():
            shutil.copy2(src, dst)

    plans = {p["floorplan_id"]: p for p in catalog.get("floorplans", [])}
    case_by_id = {c["case_id"]: c for c in catalog["cases"]}
    counts = {x["case_id"]: (x["n_static_photos"], x["n_video_frames"], x["n_inference_images"])
              for x in batch_manifest["cases"]}
    for case_id, case in case_by_id.items():
        root = batch_root / "cases" / case_id
        if not (root / "inference_image_list.csv").is_file() or not (root / "blind_input_manifest.json").is_file():
            raise FileNotFoundError(f"staged image inputs missing for {case_id}")
        anchor_cfg = None
        if case.get("room_length_m") is not None and case.get("room_width_m") is not None:
            plan = plans[case["floorplan_id"]]
            anchor = next(a for a in plan["anchors"] if a["room_type"] == case["room_type"]
                          and a["room_length_m"] == case["room_length_m"]
                          and a["room_width_m"] == case["room_width_m"])
            source_note = (f"{plan['source_path']}; visible dimension labels {anchor.get('dimension_labels_mm')} mm")
            if anchor.get("dimension_derivation"):
                source_note += "; " + anchor["dimension_derivation"]
            cfg = {
                "schema_version": "1.0", "project": "GeoFactor_OfficeBlind_V2.5_test_dataset_batch",
                "case_id": case_id, "units": "m",
                "coordinate_frame": {"name": case_id, "axes": {
                    "x": {"dimension_key": "room_length", "positive_direction": "longer explicitly dimensioned room axis"},
                    "y": {"dimension_key": "room_width", "positive_direction": "perpendicular explicitly dimensioned room axis"},
                    "z": {"positive_direction": "from floor toward ceiling"}},
                    "axis_mapping_source": "floorplan dimension lines; robust solver may exchange horizontal axes"},
                "room_anchors": {"enabled": True, "dimensions": {
                    "room_length": {"value_m": float(case["room_length_m"]), "axis": "x",
                                    "measurement_uncertainty_m": None, "source": source_note,
                                    "use_for_scale_calibration": True, "use_as_independent_test_target": False},
                    "room_width": {"value_m": float(case["room_width_m"]), "axis": "y",
                                   "measurement_uncertainty_m": None, "source": source_note,
                                   "use_for_scale_calibration": True, "use_as_independent_test_target": False}},
                    "fitting": {"model": "single_global_isotropic_scale", "allow_horizontal_axis_swap": True,
                                "loss": "huber", "measurement_uncertainty_policy": "unknown; preserved as null"}},
                "floorplan": {"floorplan_id": plan["floorplan_id"], "source_relative_path": plan["source_path"],
                              "anchor_status": anchor["anchor_status"], "extraction_method": plan["extraction_method"],
                              "area_check_only_m2": anchor.get("cross_check_area_m2")},
                "data_isolation": {"furniture_measurements_used": False,
                                   "furniture_measurement_photos_used": False,
                                   "sealed_ground_truth_used": False,
                                   "room_dimensions_used_as_independent_test_targets": False,
                                   "area_used_to_infer_dimensions": False}}
            cfg_dir = root / "config" / "metric_scale_v25"
            cfg_dir.mkdir(parents=True, exist_ok=True)
            anchor_cfg = cfg_dir / "room_anchors.yaml"
            if anchor_cfg.exists():
                raise FileExistsError(anchor_cfg)
            anchor_cfg.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
        case_manifest = {**case, "n_static_photos": counts[case_id][0], "n_video_frames": counts[case_id][1],
                         "n_inference_images": counts[case_id][2],
                         "plan_anchor_config": anchor_cfg.relative_to(root).as_posix() if anchor_cfg else None,
                         "inference_image_list_sha256": sha256(root / "inference_image_list.csv"),
                         "blind_input_manifest_sha256": sha256(root / "blind_input_manifest.json")}
        (root / "case_manifest.json").write_text(json.dumps(case_manifest, ensure_ascii=False, indent=2) + "\n",
                                                  encoding="utf-8")
        for record in batch_manifest["cases"]:
            if record["case_id"] == case_id:
                record["anchor_config"] = (str((Path("cases") / case_id / case_manifest["plan_anchor_config"]).as_posix())
                                            if anchor_cfg else None)
                record["case_manifest_sha256"] = sha256(root / "case_manifest.json")
    batch_manifest["shared_method_configs"] = [
        {"path": f"config/metric_scale_v25/{name}", "sha256": sha256(shared / name)}
        for name in ("room_wall_method.yaml", "room_length_method.yaml")]
    batch_manifest_path.write_text(json.dumps(batch_manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (batch_root / "batch_inventory_manifest.sha256").write_text(
        f"{sha256(batch_manifest_path)}  batch_inventory_manifest.json\n", encoding="ascii")
    return {"n_cases": len(case_by_id), "n_anchor_configs": sum(
        1 for c in case_by_id.values() if c.get("room_length_m") is not None and c.get("room_width_m") is not None),
        "manifest_sha256": sha256(batch_manifest_path)}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--batch-root", type=Path, required=True)
    parser.add_argument("--v25-root", type=Path, required=True)
    args = parser.parse_args()
    import json as _json
    result = complete(args.catalog, args.batch_root, args.v25_root)
    print(_json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
