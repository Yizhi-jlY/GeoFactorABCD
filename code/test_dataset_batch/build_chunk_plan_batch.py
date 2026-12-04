from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


def build(image_list: Path, window_size: int = 8, overlap: int = 2) -> dict:
    rows = list(csv.DictReader(image_list.open(encoding="utf-8-sig", newline="")))
    by_id = {r["observation_id"]: r for r in rows}
    if len(by_id) != len(rows):
        raise ValueError("observation_id values must be unique")
    if window_size > 8 or window_size < 1 or overlap < 1 or overlap >= window_size:
        raise ValueError("VGGT chunks must be 1–8 views with at least one shared-view overlap")
    static = [r["observation_id"] for r in rows if r.get("source_kind") == "static_photo"]
    videos: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        if row.get("source_kind") == "video_keyframe":
            videos[row.get("source_video") or "video"].append(row)

    chunks = []
    if not videos:
        ordered = static
        if not ordered:
            raise ValueError("case has no static or video observations")
        step = window_size - overlap
        for n, start in enumerate(range(0, len(ordered), step)):
            window = ordered[start:start + window_size]
            if n and len(window) <= overlap:
                break
            chunks.append({"chunk_id": f"chunk_static_{n:03d}", "observation_ids": window,
                           "purpose": "static room views; shared stills link the VGGT window"})
        reference = chunks[0]["chunk_id"]
    else:
        first_video = sorted(videos)[0]
        for video in videos:
            videos[video].sort(key=lambda r: (float(r.get("timestamp_ms") or 0), r["observation_id"]))
        bridge = videos[first_video][0]["observation_id"]
        reference_ids = list(dict.fromkeys([*static, bridge]))
        if len(reference_ids) > window_size:
            raise ValueError("static reference exceeds the 8-view VGGT cap")
        chunks.append({"chunk_id": "chunk_00_static_reference", "observation_ids": reference_ids,
                       "purpose": "all static photographs and a video bridge frame"})
        for video in sorted(videos):
            observations = [r["observation_id"] for r in videos[video]]
            step = window_size - overlap
            for n, start in enumerate(range(0, len(observations), step)):
                window = observations[start:start + window_size]
                if n and len(window) <= overlap:
                    break
                chunks.append({"chunk_id": f"chunk_{video}_{n:03d}", "observation_ids": window,
                               "purpose": f"video trajectory; {overlap} shared views connect adjacent windows"})
        reference = "chunk_00_static_reference"

    used = {obs for chunk in chunks for obs in chunk["observation_ids"]}
    missing = sorted(set(by_id) - used)
    if missing:
        raise RuntimeError(f"chunk plan omitted observations: {missing[:20]}")
    return {"max_views_per_forward": window_size, "reference_chunk": reference,
            "alignment_method": "RANSAC Umeyama Sim3 on exact shared-image VGGT world point maps",
            "all_static_photos_in_reference": bool(static), "all_video_frames_covered": True,
            "overlap_views": overlap, "chunks": chunks, "n_unique_observations": len(rows),
            "chunk_sizes": [len(x["observation_ids"]) for x in chunks]}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image-list", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--window-size", type=int, default=8)
    parser.add_argument("--overlap", type=int, default=2)
    args = parser.parse_args()
    result = build(args.image_list, args.window_size, args.overlap)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"n_chunks": len(result["chunks"]), "n_unique_views": result["n_unique_observations"],
                      "chunk_sizes": result["chunk_sizes"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
