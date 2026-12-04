"""Associate 2D observations into physical objects using geometry + local evidence."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from geometry_core import (camera_to_world, pad_transform, robust_obb,
                           transform_points_world_to_room, transform_mask_to_network,
                           wall_plane_lwh_mapping, geometry_model_for_category)


COMPATIBLE = {frozenset(("desk", "table")), frozenset(("cabinet", "bookcase")),
              frozenset(("bookcase", "shelf")), frozenset(("stool", "chair"))}
def _histogram(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    import cv2
    img = np.asarray(rgb, dtype=np.uint8)
    m = np.asarray(mask, dtype=np.uint8)
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    h = cv2.calcHist([hsv], [0, 1, 2], m, [4, 4, 4], [0, 180, 0, 256, 0, 256]).reshape(-1)
    h = h.astype(np.float64)
    return h / max(np.linalg.norm(h), 1e-9)


def _appearance(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.clip(np.dot(a, b), 0.0, 1.0))


def _semantic(a: str, b: str) -> float:
    if a == b:
        return 1.0
    if frozenset((a, b)) in COMPATIBLE:
        return 0.5
    return 0.0


def _nearest_overlap(a: np.ndarray, b: np.ndarray, threshold: float) -> float:
    if not len(a) or not len(b):
        return 0.0
    from scipy.spatial import cKDTree
    # Symmetric nearest-neighbour overlap: both visible surfaces must support a match.
    aa = a[::max(1, len(a) // 2000)]
    bb = b[::max(1, len(b) // 2000)]
    da = cKDTree(bb).query(aa, k=1)[0]
    db = cKDTree(aa).query(bb, k=1)[0]
    return float(0.5 * ((da < threshold).mean() + (db < threshold).mean()))


def _inside(mask: np.ndarray, x: float, y: float) -> bool:
    ix, iy = int(round(x)), int(round(y))
    return 0 <= iy < mask.shape[0] and 0 <= ix < mask.shape[1] and bool(mask[iy, ix])


def _pair_feature_count(obs_a: dict, obs_b: dict, tracks: dict) -> int:
    key = (obs_a["view_id"], obs_b["view_id"])
    rev = False
    if key not in tracks:
        key = (key[1], key[0]); rev = True
    rows = tracks.get(key, [])
    count = 0
    for r in rows:
        if rev:
            x0, y0, x1, y1 = (float(r["target_x_px"]), float(r["target_y_px"]),
                              float(r["source_x_px"]), float(r["source_y_px"]))
        else:
            x0, y0, x1, y1 = (float(r["source_x_px"]), float(r["source_y_px"]),
                              float(r["target_x_px"]), float(r["target_y_px"]))
        if _inside(obs_a["mask_original"], x0, y0) and _inside(obs_b["mask_original"], x1, y1):
            count += 1
    return count


def _pair_evidence(a: dict, b: dict, threshold_cloud: float,
                   tracks: dict) -> dict:
    semantic = _semantic(a["category"], b["category"])
    d = float(np.linalg.norm(a["centroid"] - b["centroid"]))
    geom = float(np.exp(-d / max(2.0 * threshold_cloud, 1e-9)))
    overlap = _nearest_overlap(a["points"], b["points"], threshold_cloud)
    feature_count = _pair_feature_count(a, b, tracks)
    feature = float(min(1.0, feature_count / 12.0))
    appearance = _appearance(a["appearance"], b["appearance"])
    vis_a, vis_b = a["visible"], b["visible"]
    if {vis_a, vis_b} == {"full", "partial"} or (a["truncated"] != b["truncated"]):
        occlusion = 0.85  # complementary visibility across viewpoints supports the same surface
    elif vis_a == "full" and vis_b == "full" and not a["truncated"] and not b["truncated"]:
        occlusion = 0.65
    elif vis_a == "occluded" or vis_b == "occluded" or (a["truncated"] and b["truncated"]):
        occlusion = 0.35
    else:
        occlusion = 0.55
    la, wa = a["extent_horizontal"]
    lb, wb = b["extent_horizontal"]
    size_dist = min(abs(np.log(max(la, 1e-6) / max(lb, 1e-6))) + abs(np.log(max(wa, 1e-6) / max(wb, 1e-6))),
                    abs(np.log(max(la, 1e-6) / max(wb, 1e-6))) + abs(np.log(max(wa, 1e-6) / max(lb, 1e-6))))
    shape = float(np.exp(-0.5 * size_dist))
    # Semantic category contributes only a small fraction; merge requires geometry,
    # cross-view local features, point overlap, or appearance support.
    score = (0.33 * geom + 0.23 * overlap + 0.20 * feature + 0.10 * appearance +
             0.05 * shape + 0.06 * occlusion + 0.03 * semantic)
    supporting = sum((geom >= 0.55, overlap >= 0.08, feature_count >= 4,
                      appearance >= 0.72, occlusion >= 0.80))
    same_observation_image = a["view_id"] == b["view_id"]
    return {"observation_a": a["observation_id"], "observation_b": b["observation_id"],
            "category_a": a["category"], "category_b": b["category"],
            "same_view_rejected": same_observation_image,
            "centroid_distance": d, "centroid_distance_units": a["units"],
            "geometry_score": geom, "point_cloud_overlap": overlap,
            "masked_local_feature_inliers": feature_count, "feature_score": feature,
            "appearance_score": appearance, "shape_score": shape,
            "occlusion_complementarity_score": occlusion,
            "visibility_pair": [vis_a, vis_b],
            "truncation_pair": [a["truncated"], b["truncated"]],
            "occlusion_relations_a": a.get("occlusion_relations", []),
            "occlusion_relations_b": b.get("occlusion_relations", []),
            "semantic_compatibility": semantic,
            "evidence_components": {"geometry": geom, "overlap": overlap,
                                    "masked_local_features": feature_count,
                                    "appearance": appearance, "shape": shape,
                                    "occlusion_complementarity": occlusion,
                                    "semantic": semantic},
            "independent_support_count": supporting, "association_score": score,
            "merge_candidate": bool(not same_observation_image and semantic > 0 and
                                     score >= 0.58 and supporting >= 2)}


class _UnionFind:
    def __init__(self, obs: dict[str, dict]):
        self.parent = {k: k for k in obs}
        self.views = {k: {obs[k]["view_id"]} for k in obs}

    def find(self, x: str) -> str:
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    def union(self, a: str, b: str) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return True
        if self.views[ra] & self.views[rb]:
            return False
        if len(ra) > len(rb):
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.views[ra] |= self.views[rb]
        return True


def _bootstrap_extents(points: np.ndarray, seed: int, n_boot: int = 60) -> dict:
    p = np.asarray(points, dtype=np.float64)
    if len(p) < 100:
        return {"ci95": {"L": None, "W": None, "H": None}, "method": "insufficient_points"}
    rng = np.random.default_rng(seed)
    sample_n = min(len(p), 5000)
    values = {k: [] for k in ("L", "W", "H")}
    for _ in range(n_boot):
        subset = p[rng.choice(len(p), sample_n, replace=True)]
        obb = robust_obb(subset)
        for key in values:
            values[key].append(obb.get(key))
    return {"ci95": {k: [float(x) for x in np.percentile(v, [2.5, 97.5])]
                      if all(x is not None for x in v) else None for k, v in values.items()},
            "method": "bootstrap visible fused surface point samples; does not infer hidden surfaces"}


def _plane_model(points: np.ndarray, seed: int = 42, iterations: int = 250) -> dict:
    p = np.asarray(points, dtype=np.float64)
    p = p[np.isfinite(p).all(axis=1)]
    if len(p) < 30:
        return {"status": "insufficient_points"}
    rng = np.random.default_rng(seed)
    extent = np.linalg.norm(np.percentile(p, 95, axis=0) - np.percentile(p, 5, axis=0))
    threshold = max(extent * 0.02, 1e-5)
    best = np.zeros(len(p), dtype=bool)
    for _ in range(iterations):
        q = p[rng.choice(len(p), 3, replace=False)]
        n = np.cross(q[1] - q[0], q[2] - q[0]); norm = np.linalg.norm(n)
        if norm < 1e-10:
            continue
        n /= norm
        inliers = np.abs((p - q[0]) @ n) < threshold
        if inliers.sum() > best.sum():
            best = inliers
    if best.sum() < max(30, int(0.2 * len(p))):
        return {"status": "plane_not_supported", "inliers": int(best.sum()),
                "n_points": int(len(p)), "threshold": threshold}
    q = p[best]; center = q.mean(axis=0)
    _, _, vt = np.linalg.svd(q - center, full_matrices=False)
    normal = vt[-1] / np.linalg.norm(vt[-1])
    # Plane dimensions are reported in their own observed local basis.
    u = vt[0] / np.linalg.norm(vt[0]); v = np.cross(normal, u)
    uv = (q - center) @ np.stack([u, v], axis=1)
    lo, hi = np.percentile(uv, [2, 98], axis=0)
    return {"status": "fitted_observed_plane", "center": center.tolist(),
            "normal": normal.tolist(), "basis_u": u.tolist(), "basis_v": v.tolist(),
            "plane_extents": [float(hi[0] - lo[0]), float(hi[1] - lo[1])],
            "n_points": int(len(p)), "inliers": int(best.sum()),
            "inlier_fraction": float(best.mean()), "residual_median": float(np.median(np.abs((q-center)@normal))),
            "residual_p95": float(np.percentile(np.abs((q-center)@normal), 95)),
            "surface_semantics": "observed planar surface; hidden frame/back surfaces not inferred"}


def associate(geometry_path: Path, room_frame_path: Path, scale_path: Path,
              camera_path: Path, image_list: Path, qwen_dir: Path, sam_dir: Path,
              feature_tracks_path: Path, out_dir: Path, seed: int = 42) -> dict:
    import cv2
    from PIL import Image
    z = np.load(geometry_path, allow_pickle=False)
    ids = [str(x) for x in z["observation_ids"].tolist()]
    world = z["world_points"].astype(np.float32); conf = z["conf"].astype(np.float32)
    rgb_net = z["rgb_net"]
    ext = z["ext"].astype(np.float64)
    rows = {r["observation_id"]: r for r in csv.DictReader(image_list.open(encoding="utf-8-sig", newline=""))}
    floor = json.loads(room_frame_path.read_text(encoding="utf-8"))
    room_id = str(floor.get("room_id") or "R01")
    room_type = str(floor.get("room_type") or "office")
    scale = json.loads(scale_path.read_text(encoding="utf-8"))
    scale_reliable = bool(scale.get("metric_labels_enabled"))
    unit_scale = float(scale.get("scale") or 1.0) if scale_reliable else 1.0
    origin = np.asarray(floor.get("origin_world_vggt", [0, 0, 0]), dtype=np.float64)
    Rwr = np.asarray(floor.get("R_world_to_room", np.eye(3)), dtype=np.float64)
    transforms = [pad_transform(int(z["original_sizes"][i, 0]), int(z["original_sizes"][i, 1]))
                  for i in range(len(ids))]
    camera_rows = json.loads(camera_path.read_text(encoding="utf-8"))["poses"]
    # Use a world-coordinate extent, not point count, to set a scale-free proximity gate.
    sample_world = np.concatenate([world[i][::16, ::16].reshape(-1, 3) for i in range(len(ids))])
    finite_world = sample_world[np.isfinite(sample_world).all(axis=1)]
    scene_diag = float(np.linalg.norm(np.percentile(finite_world, 95, axis=0) -
                                      np.percentile(finite_world, 5, axis=0))) if len(finite_world) else 1.0
    cloud_gate = 0.10 if scale_reliable else max(scene_diag * 0.035, 1e-4)
    observations: dict[str, dict] = {}
    occlusion_graph = []
    by_view: dict[str, list[str]] = defaultdict(list)
    for i, view in enumerate(ids):
        row = rows[view]
        stem = Path(row["normalized_path"]).stem
        qpath = qwen_dir / f"{stem}.json"
        spath = sam_dir / f"{stem}.json"
        mpath = sam_dir / "masks" / f"{stem}.npz"
        if not qpath.is_file() or not mpath.is_file():
            continue
        qrec = json.loads(qpath.read_text(encoding="utf-8"))
        masks = (np.load(mpath, allow_pickle=False)["masks"] if mpath.stat().st_size>0
                 else np.zeros((0,int(row["height_px"]),int(row["width_px"])),dtype=bool))
        with Image.open(image_list.parent / "blind_input" / row["normalized_path"]) as im:
            original_rgb = np.asarray(im.convert("RGB"))
        if original_rgb.shape[:2] != (int(row["height_px"]), int(row["width_px"])):
            raise RuntimeError(f"normalized image shape mismatch: {view}")
        tr = transforms[i]
        p_room = transform_points_world_to_room(world[i].reshape(-1, 3), origin, Rwr).reshape(world[i].shape)
        p_room *= unit_scale
        cam_points = camera_to_world(ext[i])[:3, 3]
        cam_room = (cam_points - origin) @ Rwr * unit_scale
        for local_idx, obj in enumerate(qrec.get("furniture", [])):
            if local_idx >= len(masks):
                continue
            mask_original = np.asarray(masks[local_idx], dtype=bool)
            mask_net = transform_mask_to_network(mask_original, tr)
            finite_conf = np.isfinite(conf[i])
            if not finite_conf.any():
                continue
            valid = mask_net & np.isfinite(p_room).all(axis=2) & finite_conf
            valid &= conf[i] >= np.quantile(conf[i][finite_conf], 0.35)
            yy, xx = np.where(valid)
            pts = p_room[yy, xx]
            if len(pts) > 18000:
                choose = np.linspace(0, len(pts) - 1, 18000).astype(int)
                pts = pts[choose]
            if len(pts) < 20:
                continue
            obs_id = f"{view}|inst:{local_idx:03d}"
            obb = robust_obb(pts)
            if obb.get("center") is None:
                continue
            rgb_mask = np.zeros(mask_net.shape, dtype=np.uint8)
            rgb_mask[mask_net] = 255
            hist = _histogram(rgb_net[i], mask_net)
            camera_depth_map=(world[i].reshape(-1,3) @ ext[i][:,:3].T + ext[i][:,3]).reshape(world[i].shape)[...,2]
            zvals=camera_depth_map[mask_net & np.isfinite(camera_depth_map)]
            median_depth=float(np.median(zvals)) if len(zvals) else None
            bbox = obj.get("bbox_px", [0, 0, original_rgb.shape[1], original_rgb.shape[0]])
            x0, y0, x1, y1 = [float(v) for v in bbox]
            clipped = bool(x0 <= 1 or y0 <= 1 or x1 >= original_rgb.shape[1]-2 or y1 >= original_rgb.shape[0]-2)
            category = str(obj.get("category", "other"))
            qwen_fixed_hint = bool(obj.get("fixed_structure", False))
            # Geometry type follows intrinsic category. A Qwen fixed_structure hint
            # may describe placement against a wall and must not flatten furniture.
            geometry_model = geometry_model_for_category(category,qwen_fixed_hint)
            is_fixed = geometry_model == "wall_plane"
            az = float(np.arctan2(cam_room[1] - obb["center"][1], cam_room[0] - obb["center"][0]))
            qvis = str(obj.get("visible", "unknown"))
            sam_meta = {}
            if spath.is_file():
                sm = json.loads(spath.read_text(encoding="utf-8"))
                if local_idx < len(sm.get("instances", [])):
                    sam_meta = sm["instances"][local_idx]
            rec = {"observation_id": obs_id, "view_id": view, "source_kind": row["source_kind"],
                   "timestamp_ms": float(row["timestamp_ms"]) if row["timestamp_ms"] else None,
                   "local_observation_index": local_idx, "category": category,
                   "name": str(obj.get("name", category)),
                   "visual_description": str(obj.get("visual_description", "")),
                   "fixed_structure": is_fixed, "qwen_fixed_structure_hint": qwen_fixed_hint,
                   "visible": qvis, "truncated": clipped,
                   "mask_score": sam_meta.get("score"), "mask_box_iou": sam_meta.get("mask_box_iou"),
                   "mask_area_ratio": sam_meta.get("area_ratio"),
                   "bbox_px": bbox, "mask_original": mask_original,
                   "points": pts.astype(np.float32), "centroid": np.asarray(obb["center"]),
                   "median_depth_camera": median_depth, "occlusion_relations": [],
                   "extent_horizontal": (float(obb.get("L", 0)), float(obb.get("W", 0))),
                   "observed_obb": obb, "appearance": hist, "camera_azimuth": az,
                   "units": "m" if scale_reliable else "VGGT units"}
            observations[obs_id] = rec; by_view[view].append(obs_id)

    # Pairwise 2D boundary contact plus foreground/background depth order records explicit
    # occlusion context for association audits; it is never used as the sole merge cue.
    kernel=np.ones((5,5),np.uint8)
    for view, members in by_view.items():
        for i,a_id in enumerate(members):
            a=observations[a_id]
            for b_id in members[i+1:]:
                b=observations[b_id]
                if a["median_depth_camera"] is None or b["median_depth_camera"] is None:
                    continue
                am=a["mask_original"].astype(np.uint8); bm=b["mask_original"].astype(np.uint8)
                contact=int(((cv2.dilate(am,kernel)>0) & (bm>0)).sum())
                denom=max(1,min(int(am.sum()),int(bm.sum())))
                contact_ratio=float(contact/denom)
                za,zb=a["median_depth_camera"],b["median_depth_camera"]
                separation=abs(za-zb); min_sep=max(0.02*min(za,zb),1e-4)
                if contact_ratio>0.01 and separation>min_sep:
                    front,behind=(a_id,b_id) if za<zb else (b_id,a_id)
                    rel={"view_id":view,"front_observation_id":front,"behind_observation_id":behind,
                         "mask_boundary_contact_ratio":contact_ratio,"camera_depth_separation":separation,
                         "camera_depth_units":"VGGT units","evidence":"dilated mask contact + camera-space depth ordering"}
                    occlusion_graph.append(rel)
                    observations[front]["occlusion_relations"].append({"relation":"in_front_of","observation_id":behind})
                    observations[behind]["occlusion_relations"].append({"relation":"behind","observation_id":front})

    tracks: dict[tuple[str, str], list[dict]] = defaultdict(list)
    if feature_tracks_path.is_file():
        for r in csv.DictReader(feature_tracks_path.open(encoding="utf-8-sig", newline="")):
            if r.get("fundamental_ransac_inlier", "").lower() not in {"true", "1"}:
                continue
            key = (r["source_observation_id"], r["target_observation_id"])
            tracks[key].append(r)
    # Candidate pair evidence. No model category alone can create a merge.
    pair_records = []
    obs_values = list(observations.values())
    for i, a in enumerate(obs_values):
        for b in obs_values[i + 1:]:
            if a["view_id"] == b["view_id"]:
                continue
            if _semantic(a["category"], b["category"]) <= 0:
                continue
            rec = _pair_evidence(a, b, cloud_gate, tracks)
            if rec["merge_candidate"]:
                rec["merge_rejection"] = None
            pair_records.append(rec)
    uf = _UnionFind(observations)
    accepted, rejected = [], []
    for rec in sorted(pair_records, key=lambda x: x["association_score"], reverse=True):
        if not rec["merge_candidate"]:
            rec["accepted"] = False; rec["merge_rejection"] = "insufficient_combined_evidence_or_score"
            rejected.append(rec); continue
        ok = uf.union(rec["observation_a"], rec["observation_b"])
        rec["accepted"] = ok
        if not ok:
            rec["merge_rejection"] = "would_merge_two_observations_from_same_view"
            rejected.append(rec)
        else:
            accepted.append(rec)
    groups: dict[str, list[str]] = defaultdict(list)
    for obs in observations:
        groups[uf.find(obs)].append(obs)
    # Stable physical IDs: order by earliest source view then local observation index.
    clusters = sorted((sorted(v, key=lambda x: (observations[x]["view_id"],
                                               observations[x]["local_observation_index"]))
                       for v in groups.values()), key=lambda v: v[0])
    objects = []
    object_point_sets = {}
    category_counts = defaultdict(int)
    for members in clusters:
        cats = [observations[x]["category"] for x in members]
        cat = max(sorted(set(cats)), key=lambda k: cats.count(k))
        category_counts[cat] += 1
        physical_id = f"{room_id}_{cat}_{category_counts[cat]:02d}"
        all_pts = np.concatenate([observations[x]["points"] for x in members], axis=0)
        object_point_sets[physical_id]=all_pts
        obb = robust_obb(all_pts)
        views = sorted({observations[x]["view_id"] for x in members})
        az = np.array([observations[x]["camera_azimuth"] for x in members], dtype=float)
        az_sorted = np.sort((az + 2*np.pi) % (2*np.pi))
        az_span = float(2*np.pi - np.max(np.diff(np.r_[az_sorted, az_sorted[0] + 2*np.pi]))) if len(az_sorted) > 1 else 0.0
        trunc_frac = float(np.mean([observations[x]["truncated"] for x in members]))
        full_frac = float(np.mean([observations[x]["visible"] == "full" for x in members]))
        qwen_fixed_hint_frac=float(np.mean([observations[x].get("qwen_fixed_structure_hint",False) for x in members]))
        size_conf = {"L": float(min(1, len(views)/3) * min(1, np.degrees(az_span)/120) * (1-trunc_frac)),
                     "W": float(min(1, len(views)/3) * min(1, np.degrees(az_span)/150) * (1-trunc_frac)),
                     "H": float(min(1, len(views)/2) * (0.5 + 0.5*full_frac) *
                                (1-trunc_frac) * (1.0 if floor.get("status")=="candidate_floor_aligned" else 0.0))}
        bootstrap = _bootstrap_extents(all_pts, seed + len(objects))
        dims = {}
        for axis in ("L", "W", "H"):
            value = obb.get(axis)
            confidence = size_conf[axis]
            if not scale_reliable:
                dims[axis] = {"value": None, "observed_extent_relative": value,
                              "unit": "VGGT units", "confidence": confidence,
                              "uncertainty": None, "identifiability": "absolute_scale_not_identifiable"}
            elif value is None or confidence < 0.55:
                dims[axis] = {"value": None, "observed_extent_m": value,
                              "unit": "m", "confidence": confidence,
                              "uncertainty": (None if bootstrap["ci95"].get(axis) is None else
                                              (bootstrap["ci95"][axis][1]-bootstrap["ci95"][axis][0])/2),
                              "identifiability": "partial_surface_or_axis_coverage_insufficient"}
            else:
                dims[axis] = {"value": float(value), "unit": "m", "confidence": confidence,
                              "uncertainty": (None if bootstrap["ci95"].get(axis) is None else
                                              (bootstrap["ci95"][axis][1]-bootstrap["ci95"][axis][0])/2),
                              "identifiability": "visible_fused_surface_extent; hidden_extent_not_assumed"}
        is_fixed = any(observations[x]["fixed_structure"] for x in members)
        geom_model = _plane_model(all_pts, seed=seed+len(objects)) if is_fixed else None
        object_center=obb.get("center")
        object_yaw=obb.get("yaw_rad")
        object_axes=obb.get("local_axes_room")
        object_dims=dims
        object_extents={k:obb.get(k) for k in ("L","W","H")}
        object_axis_conf=size_conf
        center_source="visible_surface_obb_center; not a hidden-volume center"
        if is_fixed:
            center_source="observed_wall_plane_center; no volume center inferred"
            if geom_model and geom_model.get("status")=="fitted_observed_plane":
                object_center=geom_model.get("center")
                plane_axes=wall_plane_lwh_mapping(geom_model)
                axis_l=np.asarray(plane_axes["axes"]["L"],dtype=float)
                axis_h=np.asarray(plane_axes["axes"]["H"],dtype=float)
                span_l=plane_axes["relative_extents"]["L"]
                span_h=plane_axes["relative_extents"]["H"]
                if floor.get("status")=="candidate_floor_aligned":
                    object_yaw=float(np.arctan2(axis_l[1],axis_l[0]))
                    object_axes=plane_axes["axes"]
                    plane_conf=float(geom_model.get("inlier_fraction",0.0)*(1-trunc_frac))
                    object_axis_conf={"L":plane_conf,"W":0.0,"H":plane_conf}
                    object_extents={"L":span_l,"W":None,"H":span_h}
                    object_dims={
                        "L":{"value":span_l if scale_reliable and plane_conf>=0.55 else None,
                            "unit":"m" if scale_reliable else "VGGT units",
                            "observed_extent_relative":None if scale_reliable else span_l,
                            "confidence":plane_conf,"uncertainty":geom_model.get("residual_p95"),
                            "identifiability":"observed wall-plane horizontal span" if plane_conf>=0.55 else "plane support/scale confidence insufficient"},
                        "W":{"value":None,"unit":"m" if scale_reliable else "VGGT units",
                            "confidence":0.0,"uncertainty":None,
                            "identifiability":"wall-plane thickness not observable"},
                        "H":{"value":span_h if scale_reliable and plane_conf>=0.55 else None,
                            "unit":"m" if scale_reliable else "VGGT units",
                            "observed_extent_relative":None if scale_reliable else span_h,
                            "confidence":plane_conf,"uncertainty":geom_model.get("residual_p95"),
                            "identifiability":"observed wall-plane vertical span" if plane_conf>=0.55 else "plane support/scale confidence insufficient"}}
                else:
                    object_axis_conf={"L":0.0,"W":0.0,"H":0.0}
                    object_dims={a:{"value":None,"unit":"VGGT units","confidence":0.0,
                                    "uncertainty":None,"identifiability":"up_axis_unreliable"}
                                 for a in ("L","W","H")}
                    object_extents={"L":None,"W":None,"H":None}
            else:
                object_axis_conf={"L":0.0,"W":0.0,"H":0.0}
                object_dims={a:{"value":None,"unit":"m" if scale_reliable else "VGGT units",
                                "confidence":0.0,"uncertainty":None,
                                "identifiability":"wall_plane_not_supported"}
                             for a in ("L","W","H")}
        objrec = {"physical_object_id": physical_id, "room_id": room_id, "room_type": room_type,
                  "name": max((observations[x]["name"] for x in members), key=len),
                  "category": cat, "observation_ids": members, "observed_views": len(views),
                  "views": views, "fixed_structure": is_fixed,
                  "geometry_model": geometry_model,
                  "observed_surface_points": int(len(all_pts)), "center": object_center,
                  "center_source": center_source,
                  "yaw_rad": object_yaw, "local_axes": object_axes,
                  "dimensions": object_dims, "observed_extent": object_extents,
                  "axis_confidence": object_axis_conf, "uncertainty_method": bootstrap["method"],
                  "uncertainty_ci95": bootstrap["ci95"],
                  "viewing_azimuth_span_deg": float(np.degrees(az_span)),
                  "truncated_observation_fraction": trunc_frac,
                  "qwen_full_visibility_fraction": full_frac,
                  "qwen_fixed_structure_hint_fraction": qwen_fixed_hint_frac,
                  "scale_source": scale.get("scale_source") if scale_reliable else "VGGT arbitrary scale; no reliable metric scale",
                  "scale_confidence": scale.get("confidence", "none"),
                  "surface_completeness": "partial; only mask-supported observed points are represented",
                  "wall_plane": geom_model, "ground_truth_used": False}
        objects.append(objrec)
        for obs_id in members:
            observations[obs_id]["physical_object_id"] = physical_id

    # Contact diagnostics for the joined-desk question. These are relations between
    # already-associated physical IDs; they never merge objects or use tape dimensions.
    spatial_relations=[];desk_relation_index=0
    desk_objects=[o for o in objects if o["category"] in {"desk","table"}]
    from scipy.spatial import cKDTree
    for i,a in enumerate(desk_objects):
        for b in desk_objects[i+1:]:
            pa=object_point_sets[a["physical_object_id"]]
            pb=object_point_sets[b["physical_object_id"]]
            pa=pa[::max(1,len(pa)//3000)];pb=pb[::max(1,len(pb)//3000)]
            near=float(cKDTree(pb).query(pa,k=1)[0].min()) if len(pa) and len(pb) else None
            top_a=float(np.percentile(pa[:,2],95)) if len(pa) else None
            top_b=float(np.percentile(pb[:,2],95)) if len(pb) else None
            top_delta=abs(top_a-top_b) if top_a is not None and top_b is not None else None
            contact_threshold=0.08 if scale_reliable else max(scene_diag*0.01,1e-4)
            contact=(near is not None and top_delta is not None and
                     near<=contact_threshold and top_delta<=2*contact_threshold)
            rel={"object_a":a["physical_object_id"],"object_b":b["physical_object_id"],
                 "relation":"desk_contact_candidate" if contact else "not_supported",
                 "surface_nn_distance":near,"top_extent_delta":top_delta,
                 "threshold":contact_threshold,
                 "units":"m" if scale_reliable else "VGGT units",
                 "evidence":"fused mask point proximity and observed top-surface height consistency",
                 "ground_truth_used":False}
            if contact:
                desk_relation_index+=1
                group_pts=np.concatenate([pa,pb],axis=0)
                group_obb=robust_obb(group_pts)
                rel["relation_id"]=f"{room_id}_desk_contact_group_{desk_relation_index:02d}"
                rel["group_geometry"]={"center":group_obb.get("center"),
                                       "yaw_rad":group_obb.get("yaw_rad"),
                                       "observed_extent":{k:group_obb.get(k) for k in ("L","W","H")},
                                       "local_axes":group_obb.get("local_axes_room"),
                                       "units":"m" if scale_reliable else "VGGT units",
                                       "status":"union of observed points only; not a third physical object"}
            spatial_relations.append(rel)

    # Deterministic object-level association rows preserve observation -> physical identity.
    association_rows = []
    for obs_id, obs in sorted(observations.items()):
        view_qwen = json.loads((qwen_dir / f"{Path(rows[obs['view_id']]['normalized_path']).stem}.json").read_text(encoding="utf-8"))
        association_rows.append({"observation_id": obs_id, "physical_object_id": obs["physical_object_id"],
                                 "room_id": room_id, "room_type_semantic": view_qwen.get("room_type_semantic_only"),
                                 "view_id": obs["view_id"], "local_observation_index": obs["local_observation_index"],
                                 "category": obs["category"], "name": obs["name"],
                                 "bbox_px": obs["bbox_px"], "visible": obs["visible"],
                                 "qwen_fixed_structure_hint": obs.get("qwen_fixed_structure_hint",False),
                                 "truncated": obs["truncated"], "mask_score": obs["mask_score"],
                                 "mask_box_iou": obs["mask_box_iou"],
                                 "observed_point_count": int(len(obs["points"])),
                                 "median_depth_camera_vggt_units": obs.get("median_depth_camera"),
                                 "occlusion_relations": obs.get("occlusion_relations", [])})
    result = {"room_id": room_id, "room_type": room_type,
              "room_identity_evidence": "one connected cross-view RGB feature graph and shared geometry; semantic room labels do not split physical rooms",
              "n_observations": len(observations), "n_physical_objects": len(objects),
              "n_accepted_association_edges": len(accepted), "n_rejected_association_edges": len(rejected),
              "association_policy": "joint geometry, mask-cloud overlap, masked local feature tracks, RGB appearance, shape, observed occlusion context and small semantic compatibility term; category alone cannot merge",
              "objects": objects, "observation_associations": association_rows,
              "spatial_relations": spatial_relations,
              "occlusion_graph": occlusion_graph,
              "pair_evidence": pair_records, "accepted_edges": accepted,
              "rejected_edges": rejected, "ground_truth_used": False,
              "scale_status": "metric" if scale_reliable else "not_metric_identifiable"}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "instance_associations.json").write_text(json.dumps(result, ensure_ascii=False, indent=2),
                                                         encoding="utf-8")
    (out_dir / "predictions.json").write_text(json.dumps({"room_id": room_id, "room_type": room_type,
                                    "case_id": floor.get("case_id"), "objects": objects,
                                    "observation_associations": association_rows,
                                    "spatial_relations": spatial_relations,
                                    "ground_truth_used": False}, ensure_ascii=False, indent=2),
                                    encoding="utf-8")
    return result


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--geometry", type=Path, required=True)
    ap.add_argument("--room-frame", type=Path, required=True)
    ap.add_argument("--scale", type=Path, required=True)
    ap.add_argument("--camera-poses", type=Path, required=True)
    ap.add_argument("--image-list", type=Path, required=True)
    ap.add_argument("--qwen", type=Path, required=True)
    ap.add_argument("--sam3", type=Path, required=True)
    ap.add_argument("--feature-tracks", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    result = associate(args.geometry, args.room_frame, args.scale, args.camera_poses,
                       args.image_list, args.qwen, args.sam3, args.feature_tracks, args.out)
    print(f"observations={result['n_observations']} objects={result['n_physical_objects']} merged_edges={result['n_accepted_association_edges']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
