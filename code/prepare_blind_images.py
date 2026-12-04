"""Validate the blind boundary and build EXIF-normalized RGB inference images."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

from PIL import Image, ImageOps


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def prepare(blind_root: Path, keyframe_manifest: Path, output_root: Path) -> dict:
    static_dir = blind_root / "static_images"
    video_dir = blind_root / "videos"
    keyframe_dir = blind_root / "keyframes"
    normalized_dir = blind_root / "normalized_images"
    normalized_dir.mkdir(parents=True, exist_ok=True)
    allow_static = {"IMG_20261201_155603.jpg", "IMG_20261201_155622.jpg",
                    "IMG_20261201_155624.jpg", "IMG_20261201_155659.jpg",
                    "IMG_20261201_155711.jpg", "IMG_20261201_155732.jpg",
                    "IMG_20261201_155850.jpg"}
    allow_video = {"01.mp4", "02.mp4"}
    actual_static = {p.name for p in static_dir.iterdir() if p.is_file()}
    actual_video = {p.name for p in video_dir.iterdir() if p.is_file()}
    if actual_static != allow_static:
        raise RuntimeError(f"blind static whitelist mismatch: {sorted(actual_static ^ allow_static)}")
    if actual_video != allow_video:
        raise RuntimeError(f"blind video whitelist mismatch: {sorted(actual_video ^ allow_video)}")
    if (blind_root / "sealed_ground_truth").exists() or any(
            "sealed" in p.name.lower() or "ground_truth" in p.name.lower()
            for p in blind_root.rglob("*")):
        raise RuntimeError("sealed Ground Truth path is present under blind inference root")
    kf = json.loads(keyframe_manifest.read_text(encoding="utf-8"))
    allowed_kf = {x["keyframe_path"] for x in kf["keyframes"]}
    actual_kf = {p.name for p in keyframe_dir.glob("*.jpg")}
    if actual_kf != allowed_kf:
        raise RuntimeError(f"keyframe manifest mismatch: missing={sorted(allowed_kf-actual_kf)}, extra={sorted(actual_kf-allowed_kf)}")

    rows = []
    normalized = []
    for src in sorted(static_dir.glob("*.jpg")):
        obs = f"still:{src.stem}"
        with Image.open(src) as im:
            exif = im.getexif()
            info = {"camera_make": exif.get(271), "camera_model": exif.get(272),
                    "datetime_original": exif.get(36867) or exif.get(306),
                    "exif_orientation": exif.get(274),
                    "focal_length_mm": exif.get(37386),
                    "gps_present_ignored": bool(exif.get(34853))}
            oriented = ImageOps.exif_transpose(im).convert("RGB")
            w, h = oriented.size
            dst_name = f"{obs.replace(':', '_')}.jpg"
            dst = normalized_dir / dst_name
            oriented.save(dst, quality=96, subsampling=0)
        row = {"observation_id": obs, "original_path": f"static_images/{src.name}",
               "normalized_path": f"normalized_images/{dst_name}", "source_kind": "static_photo",
               "source_video": "", "frame_index": "", "timestamp_ms": "",
               "width_px": w, "height_px": h, **info,
               "source_sha256": sha256(src), "normalized_sha256": sha256(dst)}
        rows.append(row); normalized.append(dst)

    for rec in kf["keyframes"]:
        src = keyframe_dir / rec["keyframe_path"]
        obs = rec["observation_id"]
        with Image.open(src) as im:
            oriented = ImageOps.exif_transpose(im).convert("RGB")
            w, h = oriented.size
            dst_name = f"{obs.replace(':', '_')}.jpg"
            dst = normalized_dir / dst_name
            oriented.save(dst, quality=96, subsampling=0)
        row = {"observation_id": obs, "original_path": f"keyframes/{src.name}",
               "normalized_path": f"normalized_images/{dst_name}", "source_kind": "video_keyframe",
               "source_video": rec["source_video"], "frame_index": rec["frame_index"],
               "timestamp_ms": rec["timestamp_ms"], "width_px": w, "height_px": h,
               "camera_make": None, "camera_model": None, "datetime_original": None,
               "exif_orientation": None, "focal_length_mm": None,
               "gps_present_ignored": False, "source_sha256": sha256(src),
               "normalized_sha256": sha256(dst)}
        rows.append(row); normalized.append(dst)

    # The image list contains only the normalized ordinary photos and selected video frames.
    list_path = output_root / "inference_image_list.csv"
    list_path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(rows[0].keys())
    with list_path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=columns); w.writeheader(); w.writerows(rows)
    manifest = {"boundary": "blind_input only; no GT files accessed",
                "n_static_photos": len(allow_static), "n_videos": len(allow_video),
                "n_selected_video_frames": len(kf["keyframes"]),
                "n_inference_images": len(rows),
                "files": [{"observation_id": r["observation_id"],
                           "normalized_path": r["normalized_path"],
                           "bytes": (blind_root / r["normalized_path"]).stat().st_size,
                           "sha256": r["normalized_sha256"]} for r in rows],
                "gps_values": "not read or stored; presence-only flag recorded",
                "measurement_sources": "not present under blind_input"}
    manifest_path = output_root / "normalized_inputs_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    manifest_hash = sha256(manifest_path)
    (output_root / "normalized_inputs_manifest.sha256").write_text(
        f"{manifest_hash}  normalized_inputs_manifest.json\n", encoding="ascii")
    return {"rows": rows, "manifest": manifest}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--blind-root", type=Path, required=True)
    ap.add_argument("--keyframes-manifest", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    result = prepare(args.blind_root, args.keyframes_manifest, args.out)
    print(json.dumps({"n_images": len(result["rows"]),
                      "n_video_keyframes": result["manifest"]["n_selected_video_frames"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
