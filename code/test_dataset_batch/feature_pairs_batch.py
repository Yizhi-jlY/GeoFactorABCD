from __future__ import annotations

import argparse
import csv
import sys
from itertools import combinations
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT))
from feature_pairs import match_pair


SUMMARY_FIELDS = ["source_observation_id", "target_observation_id", "source_image", "target_image",
                  "source_size_px", "target_size_px", "n_source_keypoints", "n_target_keypoints",
                  "n_ratio_matches", "n_fundamental_inliers", "fundamental_inlier_ratio",
                  "phash_hamming", "homography_inliers", "homography_inlier_ratio",
                  "likely_near_duplicate", "fundamental_matrix", "pose_use"]
TRACK_FIELDS = ["source_observation_id", "target_observation_id", "match_index", "source_x_px",
                "source_y_px", "target_x_px", "target_y_px", "descriptor_distance",
                "fundamental_ransac_inlier"]


def _pairs(rows: list[dict]) -> list[tuple[dict, dict]]:
    static = [r for r in rows if r.get("source_kind") == "static_photo"]
    video_groups: dict[str, list[dict]] = {}
    for row in rows:
        if row.get("source_kind") == "video_keyframe":
            video_groups.setdefault(row.get("source_video") or "video", []).append(row)
    if not video_groups:
        return list(combinations(static, 2))

    pairs: list[tuple[dict, dict]] = list(combinations(static, 2))
    for video_id, frames in sorted(video_groups.items()):
        frames.sort(key=lambda r: (float(r.get("timestamp_ms") or 0), r["observation_id"]))
        pairs.extend(zip(frames, frames[1:]))
        # Connect each static view to a sparse temporal scaffold. This keeps the
        # track graph useful without an O(number_of_frames × number_of_photos) join.
        if frames and static:
            n_links = min(16, len(frames))
            indices = sorted(set(round(i * (len(frames) - 1) / max(n_links - 1, 1)) for i in range(n_links)))
            anchors = [frames[i] for i in indices]
            pairs.extend((still, frame) for still in static for frame in anchors)
    unique: dict[tuple[str, str], tuple[dict, dict]] = {}
    for a, b in pairs:
        key = tuple(sorted((a["observation_id"], b["observation_id"])))
        unique[key] = (a, b)
    return list(unique.values())


def run(image_list: Path, blind_root: Path, summary_path: Path, tracks_path: Path) -> dict:
    rows = list(csv.DictReader(image_list.open(encoding="utf-8-sig", newline="")))
    images = {r["observation_id"]: (blind_root / r["normalized_path"], r) for r in rows}
    pairs = _pairs(rows)
    summaries, tracks = [], []
    for index, (a, b) in enumerate(pairs, 1):
        pa, pb = images[a["observation_id"]][0], images[b["observation_id"]][0]
        if not pa.is_file() or not pb.is_file():
            raise FileNotFoundError(f"normalized input missing for pair {a['observation_id']} / {b['observation_id']}")
        summary, rows_out = match_pair(pa, pb, a["observation_id"], b["observation_id"])
        summaries.append(summary)
        tracks.extend(rows_out)
        if index % 100 == 0:
            print(f"feature_pairs={index}/{len(pairs)}", flush=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        for row in summaries:
            value = dict(row)
            value["source_size_px"] = str(value["source_size_px"])
            value["target_size_px"] = str(value["target_size_px"])
            value["fundamental_matrix"] = str(value["fundamental_matrix"])
            writer.writerow(value)
    with tracks_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=TRACK_FIELDS)
        writer.writeheader()
        writer.writerows(tracks)
    return {"n_images": len(rows), "n_pairs": len(summaries), "n_tracks": len(tracks),
            "n_inlier_pairs": sum(int(r["n_fundamental_inliers"]) >= 8 for r in summaries),
            "policy": "all static pairs; adjacent video frames; sparse static-to-video anchors"}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image-list", type=Path, required=True)
    parser.add_argument("--blind-root", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--tracks", type=Path, required=True)
    args = parser.parse_args()
    import json
    print(json.dumps(run(args.image_list, args.blind_root, args.summary, args.tracks), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
