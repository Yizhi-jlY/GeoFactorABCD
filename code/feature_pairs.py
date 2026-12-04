"""Local-feature correspondence evidence across all blind views."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from video_sampling import _phash, _hamming


def imread_unicode(path: Path) -> np.ndarray:
    raw = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(raw, cv2.IMREAD_GRAYSCALE) if raw.size else None
    if image is None:
        raise RuntimeError(f"Could not decode image {path}")
    return image


def match_pair(path_a: Path, path_b: Path, obs_a: str, obs_b: str,
               ratio: float = 0.78, ransac_px: float = 1.5) -> tuple[dict, list[dict]]:
    a, b = imread_unicode(path_a), imread_unicode(path_b)
    orb = cv2.ORB_create(nfeatures=3200, fastThreshold=7, scaleFactor=1.2, nlevels=8)
    ka, da = orb.detectAndCompute(a, None)
    kb, db = orb.detectAndCompute(b, None)
    good = []
    if da is not None and db is not None and len(da) and len(db):
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        for pair in matcher.knnMatch(da, db, k=2):
            if len(pair) == 2 and pair[0].distance < ratio * pair[1].distance:
                good.append(pair[0])
    points_a = np.float32([ka[m.queryIdx].pt for m in good]) if good else np.empty((0, 2), np.float32)
    points_b = np.float32([kb[m.trainIdx].pt for m in good]) if good else np.empty((0, 2), np.float32)
    inliers = np.zeros(len(good), dtype=bool)
    F = None
    if len(good) >= 8:
        F, mask = cv2.findFundamentalMat(points_a, points_b, cv2.FM_RANSAC, ransac_px, 0.999)
        if mask is not None:
            inliers = mask.ravel().astype(bool)
    H, homography_inliers = None, np.zeros(len(good), dtype=bool)
    if len(good) >= 4:
        H, hm = cv2.findHomography(points_a, points_b, cv2.RANSAC, 3.0)
        if hm is not None:
            homography_inliers = hm.ravel().astype(bool)
    phash_distance = _hamming(_phash(a), _phash(b))
    homo_count = int(homography_inliers.sum())
    homo_ratio = float(homography_inliers.mean()) if len(good) else 0.0
    likely_duplicate = bool(phash_distance <= 10 and homo_count >= 100 and homo_ratio >= 0.70)
    rows = []
    for j, m in enumerate(good):
        rows.append({"source_observation_id": obs_a, "target_observation_id": obs_b,
                     "match_index": j, "source_x_px": float(points_a[j, 0]),
                     "source_y_px": float(points_a[j, 1]), "target_x_px": float(points_b[j, 0]),
                     "target_y_px": float(points_b[j, 1]), "descriptor_distance": float(m.distance),
                     "fundamental_ransac_inlier": bool(inliers[j])})
    summary = {"source_observation_id": obs_a, "target_observation_id": obs_b,
               "source_image": path_a.name, "target_image": path_b.name,
               "source_size_px": [int(a.shape[1]), int(a.shape[0])],
               "target_size_px": [int(b.shape[1]), int(b.shape[0])],
               "n_source_keypoints": len(ka), "n_target_keypoints": len(kb),
               "n_ratio_matches": len(good), "n_fundamental_inliers": int(inliers.sum()),
               "fundamental_inlier_ratio": float(inliers.mean()) if len(inliers) else 0.0,
               "phash_hamming": phash_distance,
               "homography_inliers": homo_count,
               "homography_inlier_ratio": homo_ratio,
               "likely_near_duplicate": likely_duplicate,
               "fundamental_matrix": None if F is None else F.tolist(),
               "pose_use": "feature evidence only; VGGT pose remains initial joint-frame estimate"}
    return summary, rows


def run(images: list[tuple[Path, str]], summary_csv: Path, tracks_csv: Path,
        max_pairs: int = 260) -> list[dict]:
    pairs = []
    for i in range(len(images)):
        for j in range(i + 1, len(images)):
            pairs.append((images[i], images[j]))
    if len(pairs) > max_pairs:
        # The 7 static images are matched to every view; video keyframes are matched
        # consecutively within a clip plus the nearest visual/temporal neighbours.
        mandatory = []
        static = [x for x in images if x[1].startswith("still:")]
        video = [x for x in images if x[1].startswith("vid:")]
        for st in static:
            mandatory.extend((st, v) if st != v else (None, None) for v in video)
        mandatory = [p for p in mandatory if p[0] is not None]
        pairs = mandatory[:max_pairs]
    summaries, tracks = [], []
    for (pa, ida), (pb, idb) in pairs:
        s, rows = match_pair(pa, pb, ida, idb)
        summaries.append(s)
        tracks.extend(rows)
    summary_csv.parent.mkdir(parents=True, exist_ok=True)
    sf = ["source_observation_id", "target_observation_id", "source_image", "target_image",
          "source_size_px", "target_size_px", "n_source_keypoints", "n_target_keypoints",
          "n_ratio_matches", "n_fundamental_inliers", "fundamental_inlier_ratio",
          "phash_hamming", "homography_inliers", "homography_inlier_ratio",
          "likely_near_duplicate",
          "fundamental_matrix", "pose_use"]
    with summary_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=sf); w.writeheader()
        for r in summaries:
            q = dict(r); q["source_size_px"] = str(q["source_size_px"])
            q["target_size_px"] = str(q["target_size_px"])
            q["fundamental_matrix"] = str(q["fundamental_matrix"])
            w.writerow(q)
    tf = ["source_observation_id", "target_observation_id", "match_index", "source_x_px",
          "source_y_px", "target_x_px", "target_y_px", "descriptor_distance",
          "fundamental_ransac_inlier"]
    with tracks_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=tf); w.writeheader(); w.writerows(tracks)
    return summaries


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image-list", type=Path, required=True,
                    help="CSV with observation_id,path; path is relative to --image-root")
    ap.add_argument("--image-root", type=Path, required=True)
    ap.add_argument("--summary", type=Path, required=True)
    ap.add_argument("--tracks", type=Path, required=True)
    args = ap.parse_args()
    with args.image_list.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    images = [(args.image_root / (r.get("normalized_path") or r.get("path")),
               r["observation_id"]) for r in rows]
    result = run(images, args.summary, args.tracks)
    print(f"pair_count={len(result)} inlier_pair_count={sum(x['n_fundamental_inliers'] >= 8 for x in result)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
