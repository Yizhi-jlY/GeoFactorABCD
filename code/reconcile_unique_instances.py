"""V2.1 blind post-process: projection-supported one-object-per-ID fusion.

Inputs are the frozen V2 blind outputs in baseline_v2/ plus a V2.1 projection
probe generated from RGB masks, VGGT geometry, camera poses and depth. No sealed
measurement source is read. Outputs are new files in the V2.1 root.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from associate_instances import _plane_model
from geometry_core import (pad_transform, robust_obb, transform_mask_to_network,
                           transform_points_world_to_room, wall_plane_lwh_mapping,
                           geometry_model_for_category, fuse_per_view_extents,
                           WALL_PLANE_CATEGORIES)

ROOT = Path(__file__).resolve().parents[1]

COMPATIBLE = {frozenset(("desk", "table")), frozenset(("cabinet", "bookcase")),
              frozenset(("bookcase", "shelf")), frozenset(("stool", "chair"))}
FIXED = WALL_PLANE_CATEGORIES


def _read_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _majority(values: list[str], fallback: str = "unknown") -> str:
    values = [x for x in values if x]
    return Counter(values).most_common(1)[0][0] if values else fallback


def _group_evidence(probe_rows: list[dict], objects: dict[str, dict]) -> list[dict]:
    grouped = defaultdict(list)
    for row in probe_rows:
        a, b = row["physical_object_a"], row["physical_object_b"]
        if a == b or a not in objects or b not in objects:
            continue
        ca, cb = objects[a].get("category", "unknown"), objects[b].get("category", "unknown")
        sem_ok = ca == cb or frozenset((ca, cb)) in COMPATIBLE
        group_key = tuple(sorted((a, b)))
        rec = dict(row)
        rec["semantic_compatible"] = sem_ok
        grouped[group_key].append(rec)

    results = []
    for (a, b), rows in grouped.items():
        compatible = [r for r in rows if r["semantic_compatible"]]
        eligible = [r for r in compatible
            if float(r["point_cloud_overlap"]) >= .50
            and float(r["projection_mask_hit_rate_mean"] or 0) >= .55
            and float(r["projection_depth_match_rate_mean"] or 0) >= .75
            and float(r["projection_median_depth_rel_error_mean"] or 1) <= .15]
        occlusion_eligible = [r for r in compatible
            if float(r["point_cloud_overlap"]) >= .55
            and float(r["appearance_score"]) >= .60
            and float(r["projection_depth_match_rate_mean"] or 0) >= .85
            and float(r["projection_median_depth_rel_error_mean"] or 1) <= .15]
        strong_single = [r for r in compatible
            if float(r["point_cloud_overlap"]) >= .70
            and float(r["projection_mask_hit_rate_mean"] or 0) >= .75
            and float(r["projection_depth_match_rate_mean"] or 0) >= .90
            and float(r["projection_median_depth_rel_error_mean"] or 1) <= .10
            and float(r["appearance_score"]) >= .50]
        multi_reprojection = [r for r in compatible
            if float(r["point_cloud_overlap"]) >= .65
            and float(r["projection_mask_hit_rate_mean"] or 0) >= .35
            and float(r["projection_depth_match_rate_mean"] or 0) >= .85
            and float(r["projection_median_depth_rel_error_mean"] or 1) <= .12]
        geometry_support = [r for r in compatible
            if float(r["point_cloud_overlap"]) >= .75
            and float(r["projection_mask_hit_rate_mean"] or 0) >= .30
            and float(r["projection_depth_match_rate_mean"] or 0) >= .90
            and float(r["projection_median_depth_rel_error_mean"] or 1) <= .08]
        wall_plane_single = [r for r in compatible
            if objects[a].get("geometry_model")=="wall_plane" and objects[b].get("geometry_model")=="wall_plane"
            and float(r["point_cloud_overlap"]) >= .80
            and float(r["projection_mask_hit_rate_mean"] or 0) >= .80
            and float(r["projection_depth_match_rate_mean"] or 0) >= .90
            and float(r["projection_median_depth_rel_error_mean"] or 1) <= .12]
        center_a=np.asarray(objects[a].get("center") or [np.inf]*3,dtype=np.float64)
        center_b=np.asarray(objects[b].get("center") or [-np.inf]*3,dtype=np.float64)
        center_distance=float(np.linalg.norm(center_a-center_b)) if np.isfinite(center_a).all() and np.isfinite(center_b).all() else None
        obs_extent_a=objects[a].get("observed_extent") or {}
        obs_extent_b=objects[b].get("observed_extent") or {}
        size_a=[float(obs_extent_a.get(k) or 0) for k in ("L","W","H")]
        size_b=[float(obs_extent_b.get(k) or 0) for k in ("L","W","H")]
        extent_diag=max(float(np.linalg.norm(size_a)),float(np.linalg.norm(size_b)))
        center_gate=max(.20,.50*extent_diag)
        occlusion_rule=bool(len(occlusion_eligible)>=5 and center_distance is not None and center_distance<=center_gate and
                            np.mean([float(r["point_cloud_overlap"]) for r in occlusion_eligible])>=.65 and
                            np.mean([float(r["projection_depth_match_rate_mean"]) for r in occlusion_eligible])>=.85)
        strong_single_rule=bool(len(strong_single)>=1 and center_distance is not None and center_distance<=center_gate)
        reprojection_rule=bool(len(multi_reprojection)>=4 and center_distance is not None and center_distance<=center_gate and
                               np.mean([float(r["projection_mask_hit_rate_mean"]) for r in multi_reprojection])>=.40 and
                               np.mean([float(r["point_cloud_overlap"]) for r in multi_reprojection])>=.70 and
                               np.mean([float(r["projection_depth_match_rate_mean"]) for r in multi_reprojection])>=.85)
        geometry_only_rule=bool(len(geometry_support)>=2 and center_distance is not None and center_distance<=center_gate and
                                np.mean([float(r["point_cloud_overlap"]) for r in geometry_support])>=.78 and
                                np.mean([float(r["projection_mask_hit_rate_mean"]) for r in geometry_support])>=.32 and
                                np.mean([float(r["projection_depth_match_rate_mean"]) for r in geometry_support])>=.92)
        wall_plane_single_rule=bool(len(wall_plane_single)>=1 and center_distance is not None and center_distance<=center_gate)
        pool = eligible if len(eligible) >= 2 else (multi_reprojection if reprojection_rule else
               geometry_support if geometry_only_rule else occlusion_eligible if occlusion_rule else
               wall_plane_single if wall_plane_single_rule else strong_single if strong_single_rule else [])
        def mean(key: str, default: float = 0.0) -> float:
            vals = [float(r[key]) for r in pool if r.get(key) not in (None, "")]
            return float(np.mean(vals)) if vals else default
        features = sum(int(float(r.get("masked_local_feature_inliers") or 0)) for r in pool)
        # Reprojection/depth evidence dominates semantics. Appearance and local
        # features refine confidence but cannot force a merge on their own.
        score = (.29 * mean("projection_mask_hit_rate_mean") +
                 .24 * mean("projection_depth_match_rate_mean") +
                 .20 * mean("point_cloud_overlap") +
                 .12 * max(0.0, 1.0 - mean("projection_median_depth_rel_error_mean", 1.0) / .20) +
                 .10 * mean("appearance_score") +
                 .05 * min(1.0, features / 12.0))
        accepted_candidate = bool(
            (len(eligible) >= 2 and score >= .62 and mean("projection_mask_hit_rate_mean") >= .58)
            or (reprojection_rule and score >= .58)
            or (geometry_only_rule and score >= .60)
            or (occlusion_rule and score >= .57)
            or (wall_plane_single_rule and score >= .65)
            or (strong_single_rule and score >= .75))
        results.append({"object_a": a, "object_b": b,
            "category_a": objects[a].get("category"), "category_b": objects[b].get("category"),
            "candidate_observation_pairs": len(rows), "eligible_projection_pairs": len(eligible),
            "strong_single_pairs": len(strong_single), "evidence_pair_count_used": len(pool),
            "mean_projection_mask_hit_rate": mean("projection_mask_hit_rate_mean"),
            "mean_projection_depth_match_rate": mean("projection_depth_match_rate_mean"),
            "mean_point_cloud_overlap": mean("point_cloud_overlap"),
            "mean_depth_relative_error": mean("projection_median_depth_rel_error_mean", 1.0),
            "mean_appearance_score": mean("appearance_score"),
            "masked_local_feature_inliers": features,
            "baseline_center_distance_vggt_units": center_distance,
            "occlusion_complementarity_rule": occlusion_rule,
            "multi_pair_projection_rule":reprojection_rule,
            "geometry_overlap_multi_pair_rule":geometry_only_rule,
            "wall_plane_single_projection_rule":wall_plane_single_rule,
            "strong_single_projection_rule":strong_single_rule,
            "fusion_rule": "strict multi-pair reprojection/depth" if len(eligible)>=2 else "masked reprojection multi-pair" if reprojection_rule else "multi-pair 3D overlap/depth" if geometry_only_rule else "occlusion-supported multi-pair geometry" if occlusion_rule else "wall-plane reprojection" if wall_plane_single_rule else "single strong reprojection+center guard" if strong_single_rule else "none",
            "semantic_compatible": bool(compatible),
            "fusion_score": float(score), "candidate_merge": accepted_candidate,
            "evidence_rows": pool if accepted_candidate else eligible[:5]})
    results.sort(key=lambda x: (x["candidate_merge"], x["fusion_score"], x["evidence_pair_count_used"]), reverse=True)
    return results


class _DSU:
    def __init__(self, ids: list[str], views: dict[str, set[str]]):
        self.parent = {x: x for x in ids}
        self.views = {x: set(views[x]) for x in ids}

    def find(self, x: str) -> str:
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    def union_if_view_unique(self, a: str, b: str) -> tuple[bool, str | None]:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return True, "already_same_component"
        common = self.views[ra] & self.views[rb]
        if common:
            return False, ";".join(sorted(common))
        if ra > rb:
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.views[ra] |= self.views[rb]
        return True, None


def _aggregate_points(obs_ids: list[str], obs_rows: dict[str, dict], image_rows: dict[str, dict],
                      npz, mask_root: Path, origin: np.ndarray, Rwr: np.ndarray,
                      scale_factor: float, conf_quantile: float, max_points_per_view: int,
                      seed: int) -> tuple[np.ndarray, dict[str, int]]:
    by_view: dict[str, np.ndarray] = {}
    for obs_id in obs_ids:
        o = obs_rows[obs_id]
        view = o["view_id"]
        if view not in image_rows:
            continue
        i = next((j for j, x in enumerate(npz["observation_ids"].tolist()) if str(x) == view), None)
        if i is None:
            continue
        row = image_rows[view]
        stem = Path(row["normalized_path"]).stem
        mask_file = mask_root / f"{stem}.npz"
        if not mask_file.is_file():
            continue
        masks = np.load(mask_file, allow_pickle=False)["masks"]
        local = int(o["local_observation_index"])
        if local >= len(masks):
            continue
        w, h = map(int, npz["original_sizes"][i])
        transform = pad_transform(w, h)
        mask = transform_mask_to_network(masks[local], transform)
        world = npz["world_points"][i].astype(np.float32)
        conf = npz["conf"][i].astype(np.float32)
        finite_conf = np.isfinite(conf)
        if not finite_conf.any():
            continue
        threshold = np.quantile(conf[finite_conf], conf_quantile)
        good = mask & np.isfinite(world).all(axis=2) & finite_conf & (conf >= threshold)
        ys, xs = np.nonzero(good)
        if not len(xs):
            continue
        if len(xs) > max_points_per_view:
            picks = np.linspace(0, len(xs)-1, max_points_per_view).astype(np.int64)
            xs, ys = xs[picks], ys[picks]
        pts = transform_points_world_to_room(world[ys, xs], origin, Rwr) * scale_factor
        pts = pts[np.isfinite(pts).all(axis=1)].astype(np.float32)
        if len(pts):
            by_view[view] = pts
    if not by_view:
        return np.empty((0, 3), dtype=np.float32), {}
    return np.concatenate(list(by_view.values())), {v: len(p) for v, p in by_view.items()}


def _voxel_average(points: np.ndarray, voxel: float) -> np.ndarray:
    if len(points) <= 1:
        return points
    keys = np.floor(points / max(voxel, 1e-8)).astype(np.int64)
    unique, inverse = np.unique(keys, axis=0, return_inverse=True)
    sums = np.zeros((len(unique), 3), dtype=np.float64)
    np.add.at(sums, inverse, points)
    counts = np.bincount(inverse, minlength=len(unique)).astype(np.float64)
    return (sums / counts[:, None]).astype(np.float32)


def _bootstrap_ci(points_by_view: dict[str, np.ndarray], seed: int, iterations: int = 30) -> dict:
    axes = ("L", "W", "H")
    if not points_by_view:
        return {a: None for a in axes}
    rng = np.random.default_rng(seed)
    views = list(points_by_view)
    values = {a: [] for a in axes}
    for _ in range(iterations):
        picked = rng.choice(views, size=len(views), replace=True)
        chunks = []
        for view in picked:
            p = points_by_view[str(view)]
            if len(p) > 1000:
                q = rng.choice(len(p), 1000, replace=False)
                p = p[q]
            chunks.append(p)
        obb = robust_obb(np.concatenate(chunks))
        for axis in axes:
            if obb.get(axis) is not None:
                values[axis].append(float(obb[axis]))
    return {a: [float(x) for x in np.percentile(values[a], [2.5, 97.5])] if values[a] else None for a in axes}


def reconcile(root: Path, seed: int = 42, max_points_per_view: int = 2500) -> dict:
    root = root.resolve()
    base = root / "baseline_v2"
    assoc_path = base / "instance_associations.json"
    pred_path = base / "predictions.json"
    probe_path = root / "projection_probe" / "projection_pair_probe.csv"
    geometry_path = base / "inference_runs" / "run_001" / "model_outputs" / "reconstruction_retry" / "geometry.npz"
    room_frame_path = base / "room_frame.json"
    scale_path = base / "scale_estimate.json"
    camera_path = base / "camera_poses.json"
    image_list_path = root / "inference_image_list.csv"
    sam_root = base / "inference_runs" / "run_001" / "model_outputs" / "sam3"
    output_names = ["predictions.json", "instance_associations.json", "object_uniqueness_report.json",
                    "merged_object_map.json", "association_conflicts.csv", "category_id_map.json"]
    for name in output_names:
        if (root / name).exists():
            raise FileExistsError(root / name)
    for p in (assoc_path, pred_path, probe_path, geometry_path, room_frame_path, scale_path,
              camera_path, image_list_path):
        if not p.is_file():
            raise FileNotFoundError(p)

    base_assoc = json.loads(assoc_path.read_text(encoding="utf-8"))
    base_pred = json.loads(pred_path.read_text(encoding="utf-8"))
    base_objects = {o["physical_object_id"]: o for o in base_pred["objects"]}
    obs_rows = {o["observation_id"]: o for o in base_assoc["observation_associations"]}
    objects_by_pid = defaultdict(list)
    for o in base_assoc["observation_associations"]:
        objects_by_pid[o["physical_object_id"]].append(o["observation_id"])
    views_by_pid = {pid: {obs_rows[x]["view_id"] for x in obs_ids} for pid, obs_ids in objects_by_pid.items()}
    image_rows = {r["observation_id"]: r for r in _read_rows(image_list_path)}
    probe_rows = _read_rows(probe_path)
    group_evidence = _group_evidence(probe_rows, base_objects)
    dsu = _DSU(sorted(base_objects), views_by_pid)
    merge_records = []
    conflict_records = []
    for item in group_evidence:
        if not item["candidate_merge"]:
            if item["candidate_observation_pairs"] >= 2:
                conflict_records.append({**item, "decision": "unresolved_low_projection_support",
                                        "reason": "insufficient independent reprojection/depth/overlap evidence"})
            continue
        ok, common = dsu.union_if_view_unique(item["object_a"], item["object_b"])
        if ok:
            merge_records.append({**item, "decision": "merged_projection_supported", "same_view_conflict": None})
        else:
            conflict_records.append({**item, "decision": "rejected_same_view_conflict",
                                     "reason": "merge would put two observations of the same view in one physical object",
                                     "conflicting_views": common})
    for conflict in conflict_records:
        if (conflict.get("decision") == "unresolved_low_projection_support" and
                dsu.find(conflict["object_a"]) == dsu.find(conflict["object_b"])):
            conflict["decision"] = "resolved_by_transitive_merge"
            conflict["reason"] = "connected through other independently projection-supported merge edges"

    components: dict[str, list[str]] = defaultdict(list)
    for pid in base_objects:
        components[dsu.find(pid)].append(pid)
    obs_to_unique = {}
    unique_groups = []
    for component_ids in components.values():
        obs_ids = sorted(o for pid in component_ids for o in objects_by_pid[pid])
        # Preserve the best-supported baseline ID as the stable V2.1 identity.
        canonical = sorted(component_ids, key=lambda pid: (-len(objects_by_pid[pid]), pid))[0]
        if len({obs_rows[x]["view_id"] for x in obs_ids}) != len(obs_ids):
            raise RuntimeError(f"same-view duplicate remains in unique group: {component_ids}")
        for o in obs_ids:
            if o in obs_to_unique:
                raise RuntimeError(f"observation assigned twice: {o}")
            obs_to_unique[o] = canonical
        unique_groups.append({"physical_object_id": canonical, "baseline_object_ids": sorted(component_ids),
                              "observation_ids": obs_ids, "observed_views": sorted({obs_rows[x]["view_id"] for x in obs_ids}),
                              "merge_confidence": float(np.mean([m["fusion_score"] for m in merge_records
                                  if m["object_a"] in component_ids and m["object_b"] in component_ids]))
                                  if len(component_ids)>1 and any(m["object_a"] in component_ids and m["object_b"] in component_ids for m in merge_records) else None})
    unique_groups.sort(key=lambda x:x["physical_object_id"])
    old_to_new = {old: obs_to_unique[obs_ids[0]] for old, obs_ids in objects_by_pid.items()}
    unresolved_conflicts = [x for x in conflict_records if x.get("decision") in
                            {"unresolved_low_projection_support", "rejected_same_view_conflict"}]
    transitive_conflicts = [x for x in conflict_records if x.get("decision") == "resolved_by_transitive_merge"]

    categories = sorted({obs_rows[x]["category"] for x in obs_rows})
    category_ids = {name: f"CAT_{i:03d}" for i, name in enumerate(categories, 1)}
    camera_doc = json.loads(camera_path.read_text(encoding="utf-8"))
    camera_map = {p["observation_id"]: p for p in camera_doc.get("poses", [])}
    feature_by_pair = {(min(e["observation_a"],e["observation_b"]),max(e["observation_a"],e["observation_b"])):e
                       for e in base_assoc.get("pair_evidence", [])}
    track_ids = {x: None for x in obs_rows}
    # Track links are built only from masked local feature inliers within one video and one fused object.
    for group in unique_groups:
        vids = defaultdict(list)
        for obs_id in group["observation_ids"]:
            video = image_rows[obs_rows[obs_id]["view_id"]].get("source_video", "")
            if video:
                vids[video].append(obs_id)
        for video, video_obs in vids.items():
            td = _DSU(video_obs, {x:{obs_rows[x]["view_id"]} for x in video_obs})
            for i, a in enumerate(video_obs):
                for b in video_obs[i+1:]:
                    e=feature_by_pair.get((min(a,b),max(a,b)))
                    if e and int(e.get("masked_local_feature_inliers",0))>=2:
                        td.union_if_view_unique(a,b)
            track_comps=defaultdict(list)
            for x in video_obs: track_comps[td.find(x)].append(x)
            serial=1
            for comp in track_comps.values():
                if len(comp)<2: continue
                track=f"TRK_{group['physical_object_id']}_{video}_{serial:02d}"; serial+=1
                for x in comp: track_ids[x]=track
        group["track_ids"] = sorted({track_ids[x] for x in group["observation_ids"] if track_ids[x]})

    z = np.load(geometry_path, allow_pickle=False)
    floor = json.loads(room_frame_path.read_text(encoding="utf-8"))
    scale = json.loads(scale_path.read_text(encoding="utf-8"))
    origin = np.asarray(floor.get("origin_world_vggt", [0,0,0]), dtype=np.float64)
    Rwr = np.asarray(floor.get("R_world_to_room", np.eye(3)), dtype=np.float64)
    metric = bool(scale.get("metric_labels_enabled"))
    scale_factor = float(scale.get("scale") or 1.0) if metric else 1.0
    per_obs_points: dict[str, np.ndarray] = {}
    points_per_unique: dict[str, list[np.ndarray]] = defaultdict(list)
    point_counts: dict[str, dict[str,int]] = defaultdict(dict)
    view_index = {str(x):i for i,x in enumerate(z["observation_ids"].tolist())}
    mask_cache = {}
    for obs_id, a in obs_rows.items():
        view = a["view_id"]
        i = view_index[view]
        row = image_rows[view]
        stem = Path(row["normalized_path"]).stem
        if stem not in mask_cache:
            mask_cache[stem] = np.load(sam_root / "masks" / f"{stem}.npz", allow_pickle=False)["masks"]
        masks = mask_cache[stem]
        local = int(a["local_observation_index"])
        if local >= len(masks):
            continue
        w, h = map(int, z["original_sizes"][i])
        tr = pad_transform(w,h)
        mask_net = transform_mask_to_network(masks[local],tr)
        world = z["world_points"][i].astype(np.float32)
        conf = z["conf"][i].astype(np.float32)
        finite_conf = np.isfinite(conf)
        if not finite_conf.any(): continue
        threshold = float(np.quantile(conf[finite_conf], .45))
        good = mask_net & np.isfinite(world).all(axis=2) & finite_conf & (conf >= threshold)
        yy,xx=np.nonzero(good)
        if not len(xx): continue
        if len(xx)>max_points_per_view:
            picks=np.linspace(0,len(xx)-1,max_points_per_view).astype(np.int64)
            xx,yy=xx[picks],yy[picks]
        pts=transform_points_world_to_room(world[yy,xx],origin,Rwr)*scale_factor
        pts=pts[np.isfinite(pts).all(axis=1)].astype(np.float32)
        if len(pts):
            per_obs_points[obs_id]=pts
            pid=obs_to_unique[obs_id]
            points_per_unique[pid].append(pts)
            point_counts[pid][view]=len(pts)

    obs_category = {x:o["category"] for x,o in obs_rows.items()}
    obs_name = {x:o.get("name") or o["category"] for x,o in obs_rows.items()}
    geometry_objects=[]
    for n, group in enumerate(unique_groups,1):
        pid=group["physical_object_id"]
        obs_ids=group["observation_ids"]
        cats=Counter(obs_category[x] for x in obs_ids)
        names=Counter(obs_name[x] for x in obs_ids)
        category=cats.most_common(1)[0][0]
        name=names.most_common(1)[0][0]
        per_view={v:p for v,p in point_counts[pid].items()}
        raw_points=np.concatenate(points_per_unique[pid]) if points_per_unique[pid] else np.empty((0,3),np.float32)
        if len(raw_points):
            extent_diag=float(np.linalg.norm(np.percentile(raw_points,[95],axis=0)[0]-np.percentile(raw_points,[5],axis=0)[0]))
            voxel=.02 if metric else max(extent_diag*.003,1e-5)
            points=_voxel_average(raw_points,voxel)
        else:
            points=np.empty((0,3),np.float32)
        base_obj=base_objects[group["baseline_object_ids"][0]]
        # Do not inherit a wall-plane type from a legacy Qwen fixed_structure hint.
        # Cabinets/bookcases remain volumetric furniture even when placed at a wall.
        wall = geometry_model_for_category(category) == "wall_plane"
        point_count=len(points)
        if wall and point_count>=30:
            extent_fusion=None
            plane=_plane_model(points,seed=seed+n,iterations=250)
            if plane.get("status")=="fitted_observed_plane":
                plane_axes=wall_plane_lwh_mapping(plane)
                l_val=plane_axes["relative_extents"]["L"]
                h_val=plane_axes["relative_extents"]["H"]
                dims={
                    "L":{"value":l_val*scale_factor if metric else None,"observed_extent_relative":l_val,"unit":"m" if metric else "VGGT units","confidence":float(plane["inlier_fraction"]),"uncertainty":None,"identifiability":"observed wall-plane horizontal span" if metric else "absolute_scale_not_identifiable"},
                    "W":{"value":None,"unit":"m" if metric else "VGGT units","confidence":0.0,"uncertainty":None,"identifiability":"wall-plane thickness unobservable"},
                    "H":{"value":h_val*scale_factor if metric else None,"observed_extent_relative":h_val,"unit":"m" if metric else "VGGT units","confidence":float(plane["inlier_fraction"]),"uncertainty":None,"identifiability":"observed wall-plane vertical span" if metric else "absolute_scale_not_identifiable"}}
                wall_plane={"status":"fitted_observed_plane",**plane}
                center=plane["center"];yaw=None;axes=plane_axes["axes"]
                geometry_model="wall_plane"
                extent={"L":l_val,"H":h_val}
            else:
                wall_plane=None;center=None;yaw=None;axes={};geometry_model="geometry_unavailable"
                dims={k:{"value":None,"unit":"VGGT units","confidence":0.0,"uncertainty":None,"identifiability":"not_observable"} for k in ("L","W","H")}
                extent={"L":None,"W":None,"H":None}
        elif not wall and point_count>=30:
            obb=robust_obb(points)
            ci=_bootstrap_ci(per_obs_points and {v:np.concatenate([per_obs_points[x] for x in obs_ids if obs_rows[x]["view_id"]==v and x in per_obs_points]) for v in {obs_rows[x]["view_id"] for x in obs_ids} if any(x in per_obs_points and obs_rows[x]["view_id"]==v for x in obs_ids)} or {},seed+n,iterations=30)
            extent={k:obb.get(k) for k in ("L","W","H")}
            complete_by_view=defaultdict(list)
            for obs_id in obs_ids:
                obs=obs_rows[obs_id]
                if obs.get("visible")=="full" and not obs.get("truncated") and obs_id in per_obs_points:
                    complete_by_view[obs["view_id"]].append(per_obs_points[obs_id])
            complete_view_points=[np.concatenate(chunks) for _,chunks in sorted(complete_by_view.items()) if chunks]
            extent_fusion=fuse_per_view_extents(complete_view_points,obb.get("local_axes_room",{}),extent,
                                                min_views=3,seed=seed+n)
            extent=extent_fusion["extents"]
            for axis in "LWH":
                if extent_fusion["ci95"].get(axis) is not None:
                    ci[axis]=extent_fusion["ci95"][axis]
            dims={}
            conf_axis={}
            for k in ("L","W","H"):
                ci_k=ci.get(k)
                rel_unc=((ci_k[1]-ci_k[0])/2) if ci_k else None
                value=extent[k]*scale_factor if metric and extent[k] is not None else None
                axis_conf=float(max(0,min(1,1-rel_unc/max(extent[k],1e-6)))) if rel_unc is not None and extent[k] else (0.25 if len(group["observed_views"])<2 else .4)
                conf_axis[k]=axis_conf
                dims[k]={"value":value,"observed_extent_relative":float(extent[k]) if extent[k] is not None else None,
                         "unit":"m" if metric else "VGGT units","confidence":axis_conf,
                         "uncertainty":(rel_unc*scale_factor if metric and rel_unc is not None else rel_unc),
                         "identifiability":"estimated_from_observed_surface_points" if metric else "absolute_scale_not_identifiable"}
            center=obb.get("center");yaw=obb.get("yaw_rad");axes=obb.get("local_axes_room",{});wall_plane=None;geometry_model="observed_surface_obb"
        else:
            center=None;yaw=None;axes={};wall_plane=None;geometry_model="geometry_unavailable"
            extent_fusion=None
            extent={"L":None,"W":None,"H":None}
            dims={k:{"value":None,"unit":"VGGT units","confidence":0.0,"uncertainty":None,"identifiability":"insufficient_observed_points"} for k in ("L","W","H")}
            conf_axis={k:0.0 for k in ("L","W","H")}
        component_ids=set(group["baseline_object_ids"])
        legacy_fixed_hint_frac=float(np.mean([bool(base_objects[x].get("fixed_structure",False))
                                              for x in group["baseline_object_ids"]])) if group["baseline_object_ids"] else 0.0
        trunc_frac=float(np.mean([bool(obs_rows[x].get("truncated",False)) for x in obs_ids])) if obs_ids else 0.0
        full_frac=float(np.mean([obs_rows[x].get("visible")=="full" for x in obs_ids])) if obs_ids else 0.0
        evidence_scores=[m["fusion_score"] for m in merge_records
                         if m["object_a"] in component_ids and m["object_b"] in component_ids]
        id_conf=float(np.mean(evidence_scores)) if evidence_scores else (0.35 if len(group["observed_views"])<=1 else 0.5)
        supporting_images=sorted({image_rows[obs_rows[x]["view_id"]]["original_path"] for x in obs_ids})
        output={"physical_object_id":pid,"room_id":"R01","room_type":"office","name":name,"category":category,
            "category_id":category_ids[category],"observation_ids":obs_ids,"observed_views":len(group["observed_views"]),
            "views":group["observed_views"],"supporting_images":supporting_images,"track_ids":group.get("track_ids",[]),
            "fixed_structure":bool(wall or category in FIXED),"geometry_model":geometry_model,
            "observed_surface_points":int(point_count),"observed_surface_points_by_view":per_view,
            "center":center,"center_x":center[0] if center else None,"center_y":center[1] if center else None,"center_z":center[2] if center else None,
            "center_source":"visible mask-supported fused surface points; not a hidden-volume center" if center else "not_observable",
            "yaw_rad":yaw,"yaw":yaw,"local_axes":axes,"dimensions":dims,"observed_extent":extent,
            "legacy_fixed_structure_hint_fraction":legacy_fixed_hint_frac,
            "truncated_observation_fraction":trunc_frac,
            "qwen_full_visibility_fraction":full_frac,
            "geometry_model_selection_reason":"intrinsic planar fixture category" if wall else "volumetric furniture category; Qwen fixed-structure hint ignored",
            "extent_fusion_method":(extent_fusion.get("method_by_axis") if extent_fusion else None),
            "extent_fusion_view_count":(extent_fusion.get("view_count") if extent_fusion else None),
            "extent_fusion_ci95_method":(extent_fusion.get("ci95_method") if extent_fusion else "wall-plane fit; hidden extents not inferred"),
            "extent_fusion_view_spread95":(extent_fusion.get("view_extent_spread95") if extent_fusion else None),
            "axis_confidence":conf_axis if not wall and point_count>=30 else {k:(dims.get(k,{}).get("confidence",0)) for k in ("L","W","H")},
            "uncertainty_method":("RANSAC fit to observed planar points; hidden extent not inferred" if wall else
                                  "bootstrap median of complete-view extents when at least three complete views exist; pooled visible-surface fallback otherwise"),
            "uncertainty_ci95":ci if not wall and point_count>=30 else None,
            "identity_confidence":id_conf,"identity_confidence_level":"high" if id_conf>=.75 else "medium" if id_conf>=.55 else "low",
            "scale_source":scale.get("scale_source"),"scale_confidence":scale.get("confidence"),
            "surface_completeness":"partial; only mask-supported observed surfaces are represented",
            "wall_plane":wall_plane,"is_unique":True,"ground_truth_used":False}
        geometry_objects.append(output)

    # Stable video track IDs are distinct from unique physical_object_id values.
    for o in geometry_objects:
        o["track_ids"] = sorted({track_ids[x] for x in o["observation_ids"] if track_ids.get(x)})

    observation_out=[]
    for obs_id,a in obs_rows.items():
        new_pid=obs_to_unique[obs_id]
        category=obs_category[obs_id]
        observation_out.append({**a,"physical_object_id":new_pid,"category_id":category_ids[category],
                                "track_id":track_ids.get(obs_id),"is_unique_assignment":True})
    pair_evidence=[]
    for e in base_assoc.get("pair_evidence",[]):
        aa,bb=e["observation_a"],e["observation_b"]
        pair_evidence.append({**e,"physical_object_a":obs_to_unique.get(aa),"physical_object_b":obs_to_unique.get(bb),
                              "same_physical_object_after_fusion":bool(obs_to_unique.get(aa)==obs_to_unique.get(bb))})
    relation_seen=set(); relations=[]
    for rel in base_assoc.get("spatial_relations",[]):
        a=old_to_new.get(rel.get("object_a"),rel.get("object_a"));b=old_to_new.get(rel.get("object_b"),rel.get("object_b"))
        if not a or not b or a==b: continue
        key=(a,b,rel.get("relation"))
        if key in relation_seen:continue
        relation_seen.add(key);relations.append({**rel,"object_a":a,"object_b":b})
    out_assoc={"room_id":"R01","room_type":"office","room_identity_evidence":base_assoc.get("room_identity_evidence"),
        "n_observations":len(observation_out),"n_physical_objects":len(geometry_objects),
        "n_accepted_association_edges":len(base_assoc.get("accepted_edges",[]))+len(merge_records),
        "n_rejected_association_edges":len(base_assoc.get("rejected_edges",[]))+len(unresolved_conflicts),
        "association_policy":"V2.1 projection/depth/overlap-aware group fusion with a same-view uniqueness constraint; category semantics are compatibility-only",
        "observations":observation_out,"observation_associations":observation_out,"objects":geometry_objects,
        "spatial_relations":relations,"occlusion_graph":base_assoc.get("occlusion_graph",[]),
        "pair_evidence":pair_evidence,"accepted_edges":base_assoc.get("accepted_edges",[])+merge_records,
        "rejected_edges":base_assoc.get("rejected_edges",[])+unresolved_conflicts,
        "resolved_by_transitive_merge":transitive_conflicts,"ground_truth_used":False,
        "scale_status":scale.get("status"),"merge_evidence_source":"blind RGB masks + common-room point overlap + cross-view reprojection/depth + appearance + occlusion + masked local features"}
    predictions={"room_id":"R01","room_type":"office","scale_status":scale.get("status"),
        "units":"metres (blind model prior, unverified)" if metric else "VGGT arbitrary units",
        "protocol_id":"office_blind_v2_1_unique_instances","objects":geometry_objects,
        "observation_associations":observation_out,"spatial_relations":relations,
        "ground_truth_used":False}
    mapping={"schema":"V2.1 baseline-to-unique physical object map","ground_truth_used":False,
        "baseline_object_to_v2_1_physical_object_id":old_to_new,
        "observation_id_to_physical_object_id":obs_to_unique,
        "unique_components":unique_groups,
        "accepted_projection_merges":merge_records,
        "candidate_resolution_records":conflict_records,
        "resolved_by_transitive_merge":transitive_conflicts,
        "unresolved_or_rejected_candidates":unresolved_conflicts}
    baseline_count=len(base_objects); obs_count=len(obs_rows)
    duplicate_assignments=obs_count-len(obs_to_unique)
    same_view_violations=sum(len(g["observed_views"])!=len(g["observation_ids"]) for g in unique_groups)
    uniqueness={"status":"PASS" if duplicate_assignments==0 and same_view_violations==0 else "FAIL",
        "ground_truth_used":False,"observation_count":obs_count,"baseline_physical_object_count":baseline_count,
        "v2_1_physical_object_count":len(geometry_objects),"accepted_additional_group_merges":len(merge_records),
        "candidate_group_pairs":len(group_evidence),"unresolved_or_rejected_candidate_pairs":len(unresolved_conflicts),
        "resolved_by_transitive_merge_pairs":len(transitive_conflicts),
        "observations_assigned_once":len(obs_to_unique),"duplicate_observation_assignments":duplicate_assignments,
        "same_view_duplicate_violations":same_view_violations,"per_object_is_unique_true":all(o["is_unique"] for o in geometry_objects),
        "merge_policy":{"min_independent_projection_pairs":2,"min_projection_mask_hit_rate":.55,
            "min_depth_match_rate":.75,"max_median_depth_relative_error":.15,"min_point_cloud_overlap":.50,
            "multi_pair_projection_rule":{"min_pairs":4,"min_projection_mask_hit_rate_mean":.40,
                "min_depth_match_rate_mean":.85,"min_point_overlap_mean":.70,
                "center_distance_gate":"max(0.20 VGGT units, 0.50 times the larger observed OBB diagonal)"},
            "occlusion_supported_rule":{"min_pairs":5,"min_overlap_mean":.65,"min_depth_match_mean":.85,
                "min_appearance_mean":.60,"center_distance_gate":"max(0.20 VGGT units, 0.50 times the larger observed OBB diagonal)"},
            "geometry_overlap_multi_pair_rule":{"min_pairs":2,"min_overlap_mean":.78,"min_projection_hit_mean":.32,
                "min_depth_match_mean":.92,"max_center_distance":"max(0.20 VGGT units, 0.50 times the larger observed OBB diagonal)"},
            "wall_plane_single_projection_rule":{"requires_both_wall_plane":True,"min_overlap":.80,
                "min_projection_hit":.80,"min_depth_match":.90,"max_relative_depth_error":.12},
            "semantic_category_only_merge":False,"same_view_conflict":"hard reject"},
        "limits":"Low-support candidate pairs remain separate and are listed as unresolved; no category or GT-driven forced merges.",
        "transitive_conflict_resolution":"pair candidates connected by other accepted projection-supported edges are marked resolved, not reported as unresolved"}

    # Refuse partial output trees so recovery remains auditable and non-destructive.
    files={"predictions.json":predictions,"instance_associations.json":out_assoc,
           "object_uniqueness_report.json":uniqueness,"merged_object_map.json":mapping,
           "category_id_map.json":{"schema":"category IDs are labels only; no dimension priors","mapping":category_ids}}
    for name in [*files, "association_conflicts.csv"]:
        if (root/name).exists():
            raise FileExistsError(root/name)
    for name,payload in files.items():
        (root/name).write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding="utf-8")
    conflict_csv=root/"association_conflicts.csv"
    conflict_fields=["object_a","object_b","category_a","category_b","candidate_observation_pairs",
        "eligible_projection_pairs","strong_single_pairs","mean_projection_mask_hit_rate",
        "mean_projection_depth_match_rate","mean_point_cloud_overlap","mean_depth_relative_error",
        "mean_appearance_score","masked_local_feature_inliers","fusion_score","candidate_merge","decision","reason","conflicting_views",
        "baseline_center_distance_vggt_units","multi_pair_projection_rule","occlusion_complementarity_rule","fusion_rule"]
    with conflict_csv.open("x",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=conflict_fields);w.writeheader()
        for x in group_evidence:
            conflict=next((c for c in conflict_records if c["object_a"]==x["object_a"] and c["object_b"]==x["object_b"]),None)
            accepted=next((m for m in merge_records if m["object_a"]==x["object_a"] and m["object_b"]==x["object_b"]),None)
            w.writerow({**{k:x.get(k) for k in conflict_fields if k in x},
                "decision":accepted["decision"] if accepted else conflict["decision"] if conflict else "not_merged",
                "reason":conflict.get("reason") if conflict else ("projection-supported fusion" if accepted else "not enough independent evidence"),
                "conflicting_views":conflict.get("conflicting_views") if conflict else None})
    return {"baseline_objects":baseline_count,"v2_1_unique_objects":len(geometry_objects),
            "merged_groups":len(merge_records),"observations":obs_count,"status":uniqueness["status"]}


def main()->int:
    parser=argparse.ArgumentParser();parser.add_argument("--root",type=Path,default=ROOT)
    parser.add_argument("--seed",type=int,default=42);parser.add_argument("--max-points-per-view",type=int,default=2500)
    args=parser.parse_args();print(json.dumps(reconcile(args.root,args.seed,args.max_points_per_view),ensure_ascii=False));return 0

if __name__=="__main__":raise SystemExit(main())
