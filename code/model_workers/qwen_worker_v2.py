"""Blind semantic observation worker. It emits no dimensions or 3D coordinates."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

PROJECT = Path.home() / "Desktop/GeoFactorABCD"
MODEL = Path.home() / "local/geofactor/models/Qwen3-VL-4B-Instruct-ebb281ec70b05090aa6165b016eac8ec08e71b17"
sys.path.insert(0, str(PROJECT))
from geofactor.providers.qwen import QwenVL  # noqa: E402

CATEGORIES = ["bed", "mattress", "bedside_table", "wardrobe", "desk", "table",
              "dining_chair", "chair", "sofa", "stool", "cabinet", "bookcase",
              "whiteboard", "window", "door", "tv", "monitor", "printer", "humidifier",
              "plant", "lamp", "fan", "refrigerator", "kitchen_cabinet", "countertop",
              "sink", "stove", "oven", "microwave", "washing_machine", "toilet",
              "bathtub", "shower", "vanity", "mirror", "other"]

PROMPT = """Observe this ordinary room image. Return ONLY JSON, no prose:
{
  "room_type": "bedroom|living_room|dining_room|living_dining|kitchen|bathroom|corridor|balcony|office|study|other|unknown",
  "view_quality": "wide|normal|closeup|blurred|occluded",
  "furniture": [
    {"name":"short visual name", "category":"allowed category",
     "bbox_2d":[x0,y0,x1,y1], "visible":"full|partial|occluded",
     "visual_description":"color, material, distinctive visible features",
     "fixed_structure":false}
  ]
}
Rules:
- Coordinates use the original input image pixels, normalized to integer range 0..1000.
- List visible physical object observations separately when a visible seam or gap indicates separate objects.
- Include fixed structures such as a window, door or whiteboard with fixed_structure=true.
- Do not output any real-world lengths, widths, heights, distances, camera poses or 3D coordinates.
- Do not infer metric dimensions or merge observations from different images.
- Do not invent objects outside visible pixels.
- Allowed categories: %s.
""" % ", ".join(CATEGORIES)


def _load_model(log_path: Path, model_path: Path):
    attempts = [
        dict(max_new_tokens=1200, local_files_only=True, enable_thinking=False,
             max_pixels=768 * 28 * 28, log_path=log_path),
        dict(max_new_tokens=1200, local_files_only=True, max_pixels=768 * 28 * 28,
             log_path=log_path),
        dict(max_new_tokens=1200, local_files_only=True, log_path=log_path),
    ]
    last = None
    for kwargs in attempts:
        try:
            return QwenVL(str(model_path), **kwargs)
        except TypeError as exc:
            last = exc
    raise last


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--blind-root", type=Path, required=True)
    ap.add_argument("--image-list", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--log", type=Path, required=True)
    ap.add_argument("--model", type=Path, default=MODEL)
    args = ap.parse_args()
    if any("ground_truth" in p.name.lower() or "sealed" in p.name.lower()
           for p in args.blind_root.rglob("*")):
        raise SystemExit("sealed GT marker found under inference root")
    args.out.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(args.image_list.open(encoding="utf-8-sig", newline="")))
    model = _load_model(args.log, args.model)
    bad = 0
    for i, row in enumerate(rows, 1):
        relative = row["normalized_path"]
        path = args.blind_root / relative
        if not path.is_file():
            raise SystemExit(f"blind image is missing: {relative}")
        from PIL import Image
        with Image.open(path) as image:
            w, h = image.size
        try:
            rec = model.ask_json(PROMPT, images=[path])
        except Exception as exc:  # record the failed observation, keep the run auditable
            rec = {"error": str(exc)[:500], "room_type": "unknown", "furniture": []}
            bad += 1
        objects = []
        for idx, obj in enumerate(rec.get("furniture") or []):
            box = obj.get("bbox_2d") or []
            if len(box) != 4:
                continue
            try:
                x0, y0, x1, y1 = [float(v) for v in box]
            except (TypeError, ValueError):
                continue
            if max(x0, y0, x1, y1) <= 1.5:
                x0, y0, x1, y1 = [1000.0 * v for v in (x0, y0, x1, y1)]
            x0, x1 = sorted((max(0.0, min(1000.0, x0)), max(0.0, min(1000.0, x1))))
            y0, y1 = sorted((max(0.0, min(1000.0, y0)), max(0.0, min(1000.0, y1))))
            if x1 - x0 < 4 or y1 - y0 < 4:
                continue
            cat = str(obj.get("category", "other")).strip().lower()
            if cat not in CATEGORIES:
                cat = "other"
            objects.append({"observation_id": row["observation_id"],
                            "local_observation_index": len(objects),
                            "name": str(obj.get("name", cat))[:80], "category": cat,
                            "bbox_px": [round(x0 * w / 1000, 2), round(y0 * h / 1000, 2),
                                        round(x1 * w / 1000, 2), round(y1 * h / 1000, 2)],
                            "visible": str(obj.get("visible", "unknown")),
                            "visual_description": str(obj.get("visual_description", ""))[:240],
                            "fixed_structure": bool(obj.get("fixed_structure", False))})
        result = {"observation_id": row["observation_id"], "image": relative,
                  "source_kind": row["source_kind"], "source_video": row["source_video"],
                  "timestamp_ms": row["timestamp_ms"], "width": w, "height": h,
                  "room_type_semantic_only": str(rec.get("room_type", "unknown")),
                  "view_quality": str(rec.get("view_quality", "unknown")),
                  "furniture": objects, "geometry_source": "none",
                  "dimension_output": "forbidden_by_inference_config"}
        (args.out / f"{Path(relative).stem}.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[{i}/{len(rows)}] {row['observation_id']}: {len(objects)} observations", flush=True)
    print(f"done: views={len(rows)} failures={bad}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
