"""Export the frozen observation-to-physical-instance associations as an audit CSV."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def export(association_path: Path, image_list: Path, output: Path) -> int:
    associations = json.loads(association_path.read_text(encoding="utf-8"))
    with image_list.open(encoding="utf-8-sig", newline="") as stream:
        views = {row["observation_id"]: row for row in csv.DictReader(stream)}
    fields = ["observation_id", "physical_object_id", "room_id", "room_type_semantic",
              "view_id", "source_kind", "source_video", "timestamp_ms", "local_observation_index",
              "category", "name", "bbox_xmin_px", "bbox_ymin_px", "bbox_xmax_px", "bbox_ymax_px",
              "visible", "truncated", "mask_score", "mask_box_iou", "observed_point_count",
              "median_depth_camera_vggt_units", "occlusion_relations"]
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in associations.get("observation_associations", []):
            view = views.get(row.get("view_id") or row["observation_id"], {})
            bbox = row.get("bbox_px") or [None] * 4
            writer.writerow({"observation_id": row.get("observation_id"),
                "physical_object_id": row.get("physical_object_id"), "room_id": row.get("room_id"),
                "room_type_semantic": row.get("room_type_semantic"), "view_id": row.get("view_id"),
                "source_kind": view.get("source_kind"), "source_video": view.get("source_video"),
                "timestamp_ms": view.get("timestamp_ms"),
                "local_observation_index": row.get("local_observation_index"),
                "category": row.get("category"), "name": row.get("name"),
                "bbox_xmin_px": bbox[0], "bbox_ymin_px": bbox[1],
                "bbox_xmax_px": bbox[2], "bbox_ymax_px": bbox[3],
                "visible": row.get("visible"), "truncated": row.get("truncated"),
                "mask_score": row.get("mask_score"), "mask_box_iou": row.get("mask_box_iou"),
                "observed_point_count": row.get("observed_point_count"),
                "median_depth_camera_vggt_units": row.get("median_depth_camera_vggt_units"),
                "occlusion_relations": json.dumps(row.get("occlusion_relations", []), ensure_ascii=False)})
    return len(associations.get("observation_associations", []))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--associations", type=Path, required=True)
    parser.add_argument("--image-list", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(f"rows={export(args.associations, args.image_list, args.out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
