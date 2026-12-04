"""Blind cross-view projection support diagnostic for proposed object merges.

Uses only frozen V2 blind geometry, masks, camera poses, RGB feature evidence,
and predictions. It does not access sealed measurements.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from geometry_core import pad_transform, transform_mask_to_network


def probe(root: Path, output: Path, min_score: float = .38, max_points: int = 800,
          depth_rel_tol: float = .15) -> dict:
    base = root / "baseline_v2"
    run = base / "inference_runs" / "run_001"
    recon = run / "model_outputs" / "reconstruction_retry"
    geom_path = recon / "geometry.npz"
    room_path = recon / "geometry_room_frame.npz"
    mask_root = run / "model_outputs" / "sam3" / "masks"
    assoc = json.loads((base / "instance_associations.json").read_text(encoding="utf-8"))
    cameras = json.loads((base / "camera_poses.json").read_text(encoding="utf-8"))
    predictions = json.loads((base / "predictions.json").read_text(encoding="utf-8"))
    scale = json.loads((base / "scale_estimate.json").read_text(encoding="utf-8"))
    floor = json.loads((base / "room_frame.json").read_text(encoding="utf-8"))
    with (base / "inference_image_list.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = {r["observation_id"]: r for r in csv.DictReader(f)}
    z = np.load(geom_path, allow_pickle=False)
    zr = np.load(room_path, allow_pickle=False)
    ids = [str(x) for x in z["observation_ids"].tolist()]
    idx = {x: i for i, x in enumerate(ids)}
    poses = {x["observation_id"]: x for x in cameras["poses"]}
    obs = {x["observation_id"]: x for x in assoc["observation_associations"]}
    owner = {x["observation_id"]: x["physical_object_id"] for x in assoc["observation_associations"]}
    obj_map = {o["physical_object_id"]: o for o in predictions["objects"]}
    origin = np.asarray(floor.get("origin_world_vggt", [0, 0, 0]), dtype=np.float64)
    Rwr = np.asarray(floor.get("R_world_to_room", np.eye(3)), dtype=np.float64)
    metric = bool(scale.get("metric_labels_enabled"))
    scale_factor = float(scale.get("scale") or 1.0) if metric else 1.0
    masks_cache: dict[str, np.ndarray] = {}
    point_cache: dict[str, np.ndarray] = {}

    def original_mask(observation_id: str) -> np.ndarray:
        if observation_id in masks_cache:
            return masks_cache[observation_id]
        item = obs[observation_id]
        row = rows[item["view_id"]]
        stem = Path(row["normalized_path"]).stem
        data = np.load(mask_root / f"{stem}.npz", allow_pickle=False)
        masks = data["masks"]
        local = int(item["local_observation_index"])
        mask = np.asarray(masks[local], dtype=bool)
        masks_cache[observation_id] = mask
        return mask

    def room_points(observation_id: str) -> np.ndarray:
        if observation_id in point_cache:
            return point_cache[observation_id]
        i = idx[obs[observation_id]["view_id"]]
        h, w = map(int, z["original_sizes"][i][::-1])
        tr = pad_transform(w, h)
        mask_net = transform_mask_to_network(original_mask(observation_id), tr)
        world = z["world_points"][i].astype(np.float32)
        conf = z["conf"][i].astype(np.float32)
        good_conf = np.isfinite(conf)
        if not good_conf.any():
            out = np.empty((0, 3), dtype=np.float32)
        else:
            conf_cut = np.quantile(conf[good_conf], .45)
            good = mask_net & np.isfinite(world).all(axis=2) & good_conf & (conf >= conf_cut)
            y, x = np.nonzero(good)
            if len(x) > max_points:
                take = np.linspace(0, len(x)-1, max_points).astype(np.int64)
                x, y = x[take], y[take]
            pts = world[y, x].astype(np.float64)
            out = ((pts - origin) @ Rwr * scale_factor).astype(np.float32)
        point_cache[observation_id] = out
        return out

    def directed(src: str, dst: str) -> dict:
        pts = room_points(src)
        if len(pts) < 20:
            return {"n": int(len(pts)), "projectable": 0, "mask_hit_rate": None,
                    "depth_match_rate": None, "median_depth_rel_error": None}
        dst_pose = poses[obs[dst]["view_id"]]
        ext = np.asarray(dst_pose["ext_world_to_camera_room"], dtype=np.float64)
        K = np.asarray(dst_pose["intrinsics_original_px"], dtype=np.float64)
        cam = pts @ ext[:, :3].T + ext[:, 3]
        zz = cam[:, 2]
        valid = np.isfinite(cam).all(axis=1) & (zz > 1e-5)
        uv = np.full((len(pts), 2), np.nan, dtype=np.float64)
        uv[valid, 0] = K[0, 0] * cam[valid, 0] / zz[valid] + K[0, 2]
        uv[valid, 1] = K[1, 1] * cam[valid, 1] / zz[valid] + K[1, 2]
        target_mask = original_mask(dst)
        height, width = target_mask.shape
        px = np.zeros(len(pts), dtype=np.int64); py = np.zeros(len(pts), dtype=np.int64)
        px[valid] = np.rint(uv[valid, 0]).astype(np.int64)
        py[valid] = np.rint(uv[valid, 1]).astype(np.int64)
        inside = valid & (px >= 0) & (px < width) & (py >= 0) & (py < height)
        q = np.flatnonzero(inside)
        if not len(q):
            return {"n": int(len(pts)), "projectable": 0, "mask_hit_rate": 0.0,
                    "depth_match_rate": None, "median_depth_rel_error": None}
        hits = target_mask[py[q], px[q]]
        hit_q = q[hits]
        hit_rate = float(hits.mean())
        if not len(hit_q):
            return {"n": int(len(pts)), "projectable": int(len(q)), "mask_hit_rate": hit_rate,
                    "depth_match_rate": None, "median_depth_rel_error": None}
        j = idx[obs[dst]["view_id"]]
        A = np.asarray(zr["transforms"][j], dtype=np.float64)
        xy = np.stack([uv[hit_q, 0], uv[hit_q, 1], np.ones(len(hit_q))], axis=1) @ A.T
        nx = np.rint(xy[:, 0] / np.maximum(xy[:, 2], 1e-9)).astype(np.int64)
        ny = np.rint(xy[:, 1] / np.maximum(xy[:, 2], 1e-9)).astype(np.int64)
        dm = zr["depth"][j].astype(np.float32)
        in_net = (nx >= 0) & (ny >= 0) & (nx < dm.shape[1]) & (ny < dm.shape[0])
        hit_q = hit_q[in_net]; nx = nx[in_net]; ny = ny[in_net]
        if not len(hit_q):
            return {"n": int(len(pts)), "projectable": int(len(q)), "mask_hit_rate": hit_rate,
                    "depth_match_rate": None, "median_depth_rel_error": None}
        dmap = dm[ny, nx].astype(np.float64)
        zpred = zz[hit_q]
        finite = np.isfinite(dmap) & (dmap > 1e-5) & np.isfinite(zpred)
        rel = np.abs(dmap[finite] - zpred[finite]) / np.maximum(np.maximum(np.abs(dmap[finite]), np.abs(zpred[finite])), 1e-6)
        return {"n": int(len(pts)), "projectable": int(len(q)), "mask_hit_rate": hit_rate,
                "depth_match_rate": float((rel < depth_rel_tol).mean()) if len(rel) else None,
                "median_depth_rel_error": float(np.median(rel)) if len(rel) else None}

    pair_rows = []
    # Probe all cross-cluster pairs with modest visual/point evidence; this is
    # diagnostic only and does not directly merge by semantic category.
    for e in assoc["pair_evidence"]:
        a, b = e["observation_a"], e["observation_b"]
        if e.get("same_view_rejected") or owner.get(a) == owner.get(b):
            continue
        if e.get("association_score", 0) < min_score or e.get("point_cloud_overlap", 0) < .25:
            continue
        ab, ba = directed(a, b), directed(b, a)
        vals = [x["mask_hit_rate"] for x in (ab, ba) if x["mask_hit_rate"] is not None]
        depths = [x["depth_match_rate"] for x in (ab, ba) if x["depth_match_rate"] is not None]
        pair_rows.append({"observation_a": a, "observation_b": b,
            "physical_object_a": owner[a], "physical_object_b": owner[b],
            "category_a": e["category_a"], "category_b": e["category_b"],
            "association_score": e["association_score"], "point_cloud_overlap": e["point_cloud_overlap"],
            "masked_local_feature_inliers": e["masked_local_feature_inliers"],
            "appearance_score": e["appearance_score"],
            "occlusion_complementarity_score": e["occlusion_complementarity_score"],
            "projection_mask_hit_rate_mean": float(np.mean(vals)) if vals else None,
            "projection_depth_match_rate_mean": float(np.mean(depths)) if depths else None,
            "projection_median_depth_rel_error_mean": float(np.mean([x["median_depth_rel_error"] for x in (ab,ba) if x["median_depth_rel_error"] is not None])) if any(x["median_depth_rel_error"] is not None for x in (ab,ba)) else None,
            "direction_ab": ab, "direction_ba": ba})
    output.mkdir(parents=True, exist_ok=True)
    out_csv = output / "projection_pair_probe.csv"
    fields = ["observation_a","observation_b","physical_object_a","physical_object_b",
        "category_a","category_b","association_score","point_cloud_overlap",
        "masked_local_feature_inliers","appearance_score","occlusion_complementarity_score",
        "projection_mask_hit_rate_mean","projection_depth_match_rate_mean",
        "projection_median_depth_rel_error_mean","direction_ab","direction_ba"]
    with out_csv.open("x", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
        for row in pair_rows:
            rec = dict(row)
            rec["direction_ab"] = json.dumps(rec["direction_ab"], ensure_ascii=False)
            rec["direction_ba"] = json.dumps(rec["direction_ba"], ensure_ascii=False)
            w.writerow(rec)
    summary = {"candidate_pairs_probed": len(pair_rows), "metric_scale_used": metric,
        "depth_relative_tolerance": depth_rel_tol, "max_points_per_observation_direction": max_points,
        "ground_truth_used": False,
        "mean_projection_mask_hit_rate": float(np.nanmean([r["projection_mask_hit_rate_mean"] for r in pair_rows if r["projection_mask_hit_rate_mean"] is not None])) if pair_rows else None,
        "summary_csv": "projection_pair_probe.csv"}
    (output / "projection_pair_probe_summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
    return summary


def main() -> int:
    parser=argparse.ArgumentParser()
    parser.add_argument("--root",type=Path,default=ROOT)
    parser.add_argument("--out",type=Path,default=ROOT/"projection_probe")
    parser.add_argument("--min-score",type=float,default=.30)
    parser.add_argument("--max-points",type=int,default=1500)
    parser.add_argument("--depth-rel-tol",type=float,default=.15)
    args=parser.parse_args()
    print(json.dumps(probe(args.root,args.out,args.min_score,args.max_points,args.depth_rel_tol),ensure_ascii=False))
    return 0

if __name__=="__main__":raise SystemExit(main())
