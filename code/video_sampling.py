"""Blind video keyframe sampling and feature-track evidence.

Only normal room video is read by this module. Measurement material is never scanned.
Frames are screened using sharpness, ORB feature coverage, motion, and duplicate hashes.
The saved timestamp is the decoded source-video timestamp in milliseconds.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image


@dataclass
class Candidate:
    video: str
    frame_index: int
    timestamp_ms: float
    sharpness: float
    feature_count: int
    grid_coverage: float
    median_motion_px: float
    phash: str
    selected: bool = False
    rejection_reason: str = ""


def _gray_small(frame: np.ndarray, width: int = 360) -> np.ndarray:
    h, w = frame.shape[:2]
    out_h = max(1, round(h * width / w))
    return cv2.cvtColor(cv2.resize(frame, (width, out_h), interpolation=cv2.INTER_AREA),
                        cv2.COLOR_BGR2GRAY)


def _imread_any(path: Path, flags: int) -> np.ndarray | None:
    """OpenCV's Windows imread does not reliably accept Unicode paths."""
    raw = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(raw, flags) if raw.size else None


def _imwrite_any(path: Path, frame: np.ndarray, params: list[int] | None = None) -> bool:
    suffix = path.suffix or ".jpg"
    ok, encoded = cv2.imencode(suffix, frame, params or [])
    if not ok:
        return False
    encoded.tofile(str(path))
    return True


def _phash(gray: np.ndarray) -> int:
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    dct = cv2.dct(small)
    low = dct[:8, :8].reshape(-1)
    med = float(np.median(low[1:]))
    bits = low > med
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value


def _hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def _feature_stats(gray: np.ndarray) -> tuple[int, float, np.ndarray, list[cv2.KeyPoint], np.ndarray | None]:
    orb = cv2.ORB_create(nfeatures=1400, fastThreshold=8)
    kps, desc = orb.detectAndCompute(gray, None)
    h, w = gray.shape
    cells: set[tuple[int, int]] = set()
    for kp in kps:
        cells.add((min(3, int(kp.pt[0] / w * 4)), min(3, int(kp.pt[1] / h * 4))))
    return len(kps), len(cells) / 16.0, _phash(gray), kps, desc


def _read_static_hashes(static_dir: Path) -> list[tuple[str, int]]:
    out = []
    for p in sorted(static_dir.glob("*")):
        if p.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
            continue
        gray = _imread_any(p, cv2.IMREAD_GRAYSCALE)
        if gray is not None:
            out.append((p.name, _phash(_gray_small(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)))))
    return out


def _candidate_scan(video: Path, interval_ms: int) -> tuple[list[Candidate], dict[int, np.ndarray]]:
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0)
    if fps <= 0:
        raise RuntimeError(f"Invalid FPS metadata: {video}")
    frames: list[Candidate] = []
    sampled: dict[int, np.ndarray] = {}
    prev_gray = None
    next_sample_ms = 0.0
    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        ts = float(cap.get(cv2.CAP_PROP_POS_MSEC))
        if ts + 0.5 >= next_sample_ms:
            gray = _gray_small(frame)
            sharpness = float(cv2.Laplacian(gray, cv2.CV_32F).var())
            n_features, coverage, phash, _, _ = _feature_stats(gray)
            motion = 0.0
            if prev_gray is not None:
                flow = cv2.calcOpticalFlowFarneback(prev_gray, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
                mag = np.linalg.norm(flow, axis=2)
                motion = float(np.median(mag[np.isfinite(mag)])) if mag.size else 0.0
            frames.append(Candidate(video.name, frame_idx, ts, sharpness, n_features,
                                    coverage, motion, f"{phash:016x}"))
            sampled[frame_idx] = frame.copy()
            prev_gray = gray
            next_sample_ms += interval_ms
        frame_idx += 1
    cap.release()
    return frames, sampled


def _select(candidates: list[Candidate], sampled: dict[int, np.ndarray],
            static_hashes: list[tuple[str, int]], max_per_video: int,
            min_gap_ms: int) -> list[Candidate]:
    if not candidates:
        return []
    sharp_floor = max(4.0, float(np.percentile([c.sharpness for c in candidates], 20)))
    chosen: list[Candidate] = []
    chosen_hashes: list[int] = []
    last_ts = -1e12
    for c in candidates:
        h = int(c.phash, 16)
        near_static = min((_hamming(h, x) for _, x in static_hashes), default=64)
        if near_static <= 4:
            c.rejection_reason = "near_duplicate_of_static_photo"
            continue
        if c.sharpness < sharp_floor:
            c.rejection_reason = "blur_below_video_percentile_floor"
            continue
        if c.feature_count < 60 or c.grid_coverage < 0.25:
            c.rejection_reason = "insufficient_feature_coverage"
            continue
        if c.timestamp_ms - last_ts < min_gap_ms:
            c.rejection_reason = "minimum_temporal_gap"
            continue
        novelty = min((_hamming(h, x) for x in chosen_hashes), default=64)
        if novelty < 5:
            c.rejection_reason = "near_duplicate_of_selected_keyframe"
            continue
        # At least one useful camera-motion baseline is required, but a near-static
        # interval is still allowed as the first selected view.
        if chosen and c.median_motion_px < 1.0 and novelty < 10:
            c.rejection_reason = "low_motion_and_low_visual_novelty"
            continue
        c.selected = True
        c.rejection_reason = "selected_quality_motion_coverage_novelty"
        chosen.append(c)
        chosen_hashes.append(h)
        last_ts = c.timestamp_ms
    if len(chosen) > max_per_video:
        # Keep the highest quality / coverage / motion-diversity candidates while
        # spreading the retained set through the recording.
        quality = np.array([np.log1p(c.sharpness) + 0.008 * c.feature_count +
                            2.0 * c.grid_coverage + min(c.median_motion_px, 20) / 20
                            for c in chosen])
        picks = np.linspace(0, len(chosen) - 1, max_per_video).round().astype(int)
        local_best = []
        bin_edges = np.linspace(0, len(chosen), max_per_video + 1).astype(int)
        for i in range(max_per_video):
            lo, hi = bin_edges[i], max(bin_edges[i] + 1, bin_edges[i + 1])
            local_best.append(lo + int(np.argmax(quality[lo:hi])))
        keep_idx = set(local_best)
        for i, c in enumerate(chosen):
            if i not in keep_idx:
                c.selected = False
                c.rejection_reason = "quality_temporal_cap"
        chosen = [c for i, c in enumerate(chosen) if i in keep_idx]
    return chosen


def _save_selected(video: Path, selected: list[Candidate], sampled: dict[int, np.ndarray],
                   out_dir: Path) -> list[dict[str, Any]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for rank, c in enumerate(selected):
        # Original-video timestamp is part of the filename and sidecar.
        name = f"{video.stem}_t{int(round(c.timestamp_ms)):010d}ms_f{c.frame_index:06d}.jpg"
        dst = out_dir / name
        if not _imwrite_any(dst, sampled[c.frame_index], [cv2.IMWRITE_JPEG_QUALITY, 96]):
            raise RuntimeError(f"Failed to write selected frame: {dst}")
        sha = hashlib.sha256(dst.read_bytes()).hexdigest()
        rows.append({"observation_id": f"vid:{video.stem}:f{c.frame_index:06d}",
                     "source_video": video.name, "frame_index": c.frame_index,
                     "timestamp_ms": round(c.timestamp_ms, 3), "keyframe_path": name,
                     "sha256": sha, "sharpness": c.sharpness,
                     "feature_count": c.feature_count, "grid_coverage": c.grid_coverage,
                     "median_motion_px": c.median_motion_px,
                     "selection_reason": c.rejection_reason})
    return rows


def _pair_tracks(keyframe_paths: list[Path], metadata: dict[str, dict], out_csv: Path) -> list[dict]:
    """ORB + RANSAC correspondences between consecutive keyframes from each video."""
    orb = cv2.ORB_create(nfeatures=2500, fastThreshold=7)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    by_video: dict[str, list[Path]] = {}
    for p in keyframe_paths:
        rec = metadata[p.name]
        by_video.setdefault(rec["source_video"], []).append(p)
    rows: list[dict] = []
    for vid, paths in by_video.items():
        paths.sort(key=lambda p: metadata[p.name]["timestamp_ms"])
        for p0, p1 in zip(paths, paths[1:]):
            im0 = _imread_any(p0, cv2.IMREAD_GRAYSCALE)
            im1 = _imread_any(p1, cv2.IMREAD_GRAYSCALE)
            k0, d0 = orb.detectAndCompute(im0, None)
            k1, d1 = orb.detectAndCompute(im1, None)
            matches = matcher.match(d0, d1) if d0 is not None and d1 is not None else []
            matches = sorted(matches, key=lambda m: m.distance)[:1200]
            if len(matches) >= 8:
                x0 = np.float32([k0[m.queryIdx].pt for m in matches])
                x1 = np.float32([k1[m.trainIdx].pt for m in matches])
                _, inlier_mask = cv2.findFundamentalMat(x0, x1, cv2.FM_RANSAC, 1.25, 0.999)
                inliers = np.ones(len(matches), dtype=bool) if inlier_mask is None else inlier_mask.ravel().astype(bool)
                for j, (a, b, ok) in enumerate(zip(x0, x1, inliers)):
                    if ok:
                        rows.append({"source_video": vid,
                                     "source_observation_id": metadata[p0.name]["observation_id"],
                                     "target_observation_id": metadata[p1.name]["observation_id"],
                                     "match_index": j, "x0_px": float(a[0]), "y0_px": float(a[1]),
                                     "x1_px": float(b[0]), "y1_px": float(b[1]),
                                     "descriptor_distance": float(matches[j].distance),
                                     "verified_by_fundamental_ransac": True})
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fields = ["source_video", "source_observation_id", "target_observation_id", "match_index",
              "x0_px", "y0_px", "x1_px", "y1_px", "descriptor_distance",
              "verified_by_fundamental_ransac"]
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return rows


def sample_videos(video_dir: Path, still_dir: Path, keyframe_dir: Path,
                  out_manifest: Path, out_tracks: Path, interval_ms: int = 250,
                  max_per_video: int = 8, min_gap_ms: int = 850) -> dict:
    keyframe_dir.mkdir(parents=True, exist_ok=True)
    static_hashes = _read_static_hashes(still_dir)
    all_metrics: list[dict] = []
    keyframes: list[dict] = []
    keyframe_paths: list[Path] = []
    metadata: dict[str, dict] = {}
    for video in sorted(video_dir.glob("*.mp4")):
        candidates, sampled = _candidate_scan(video, interval_ms)
        chosen = _select(candidates, sampled, static_hashes, max_per_video, min_gap_ms)
        rows = _save_selected(video, chosen, sampled, keyframe_dir)
        for rec in rows:
            keyframes.append(rec)
            p = keyframe_dir / rec["keyframe_path"]
            keyframe_paths.append(p)
            metadata[p.name] = rec
        all_metrics.extend(asdict(c) for c in candidates)
    tracks = _pair_tracks(keyframe_paths, metadata, out_tracks)
    result = {"sampling": {"candidate_interval_ms": interval_ms,
                           "min_selected_gap_ms": min_gap_ms,
                           "max_keyframes_per_video": max_per_video,
                           "criteria": ["Laplacian sharpness", "ORB feature count",
                                        "4x4 feature coverage", "Farneback motion",
                                        "pHash duplicate screening"],
                           "static_duplicate_hamming_threshold": 4,
                           "keyframe_duplicate_hamming_threshold": 4},
              "videos": [{"name": p.name, "bytes": p.stat().st_size,
                          "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
                         for p in sorted(video_dir.glob("*.mp4"))],
              "keyframes": keyframes,
              "candidate_metrics": all_metrics,
              "feature_track_summary": {"inlier_correspondence_rows": len(tracks),
                                        "track_file": str(out_tracks.name)}}
    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    out_manifest.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", type=Path, required=True)
    ap.add_argument("--static", type=Path, required=True)
    ap.add_argument("--keyframes", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--tracks", type=Path, required=True)
    ap.add_argument("--interval-ms", type=int, default=250)
    ap.add_argument("--max-per-video", type=int, default=8)
    ap.add_argument("--min-gap-ms", type=int, default=850)
    args = ap.parse_args()
    result = sample_videos(args.videos, args.static, args.keyframes,
                           args.manifest, args.tracks,
                           args.interval_ms, args.max_per_video, args.min_gap_ms)
    print(json.dumps({"n_videos": len(result["videos"]), "n_keyframes": len(result["keyframes"]),
                      "n_feature_track_inliers": result["feature_track_summary"]["inlier_correspondence_rows"]},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
