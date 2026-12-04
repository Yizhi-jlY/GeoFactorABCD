"""Build <=8-view VGGT windows with shared-view overlap from blind features."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


def build(image_list: Path, pair_summary: Path, keyframe_manifest: Path) -> dict:
    rows = list(csv.DictReader(image_list.open(encoding="utf-8-sig", newline="")))
    by_id = {r["observation_id"]: r for r in rows}
    static = [r["observation_id"] for r in rows if r["source_kind"] == "static_photo"]
    vids: dict[str, list[str]] = defaultdict(list)
    for r in rows:
        if r["source_kind"] == "video_keyframe":
            vids[r["source_video"]].append(r["observation_id"])
    for v in vids:
        vids[v].sort(key=lambda x: float(by_id[x]["timestamp_ms"]))
    kf_manifest=json.loads(keyframe_manifest.read_text(encoding="utf-8"))
    expected_video_ids={x["observation_id"] for x in kf_manifest.get("keyframes",[])}
    actual_video_ids={x for group in vids.values() for x in group}
    if expected_video_ids!=actual_video_ids:
        raise RuntimeError("selected video keyframe manifest and inference image list differ")
    edges = {}
    for r in csv.DictReader(pair_summary.open(encoding="utf-8-sig", newline="")):
        a, b = r["source_observation_id"], r["target_observation_id"]
        score = int(r["n_fundamental_inliers"])
        edges[(a, b)] = score; edges[(b, a)] = score
    def visual_score(s: str, observations: list[str]) -> int:
        return sum(edges.get((s, o), 0) for o in observations)
    def top_static(observations: list[str], count: int, exclude: set[str] | None = None) -> list[str]:
        exclude = exclude or set()
        cand = [s for s in static if s not in exclude]
        return sorted(cand, key=lambda s: (-visual_score(s, observations), s))[:count]

    chunks = []
    first_video = sorted(vids)[0]
    primary = [*static, vids[first_video][0]]
    if len(primary) > 8:
        raise ValueError("primary chunk exceeds eight views")
    chunks.append({"chunk_id": "chunk_00_static_reference", "observation_ids": primary,
                   "purpose": "all static photographs plus a video bridge frame"})
    for video in sorted(vids):
        obs = vids[video]
        if len(obs) <= 6:
            anchors = top_static(obs, 8 - len(obs))
            chunks.append({"chunk_id": f"chunk_{video[:2]}_all", "observation_ids": obs + anchors,
                           "purpose": "video views and static shared-view anchors"})
            continue
        first = obs[:6]
        anchors_first = top_static(first, 2)
        chunks.append({"chunk_id": f"chunk_{video[:2]}_a", "observation_ids": first + anchors_first,
                       "purpose": "early video trajectory with 2 feature-selected static anchors"})
        tail = obs[4:]
        anchors_tail = top_static(tail, 8 - len(tail), exclude=set(anchors_first))
        # Retain at least one static anchor from the previous window/reference when possible.
        if anchors_first and static:
            anchors_tail[-1:] = anchors_first[:1]
        chunk_tail = tail + anchors_tail
        chunk_tail = list(dict.fromkeys(chunk_tail))
        if len(chunk_tail) < 8:
            chunk_tail.extend(top_static(tail, 8 - len(chunk_tail), exclude=set(chunk_tail)))
        if len(chunk_tail) > 8:
            chunk_tail = chunk_tail[:8]
        chunks.append({"chunk_id": f"chunk_{video[:2]}_b", "observation_ids": chunk_tail,
                       "purpose": "late video trajectory with overlapping video and static anchors"})
    used = {x for c in chunks for x in c["observation_ids"]}
    missing = [r["observation_id"] for r in rows if r["observation_id"] not in used]
    if missing:
        raise RuntimeError(f"chunk plan omitted observations: {missing}")
    return {"max_views_per_forward": 8, "reference_chunk": chunks[0]["chunk_id"],
            "alignment_method": "RANSAC Umeyama Sim3 on shared-image VGGT world point maps",
            "all_static_photos_in_reference": True,
            "all_video_keyframes_covered": True, "chunks": chunks,
            "n_unique_observations": len(rows)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image-list", type=Path, required=True)
    ap.add_argument("--pair-summary", type=Path, required=True)
    ap.add_argument("--keyframes-manifest", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    result = build(args.image_list, args.pair_summary, args.keyframes_manifest)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"n_chunks": len(result["chunks"]), "n_unique_views": result["n_unique_observations"],
                      "chunk_sizes": [len(c["observation_ids"]) for c in result["chunks"]]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
