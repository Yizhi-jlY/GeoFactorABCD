"""Compile perception output into the factor-graph scene JSON consumed by the solver.

Every factor is traceable to a measurement source (mask line, plan footprint, camera
prior, floor contact). No factor may contain a GT size or a GT pose. Guard/test factors
are produced by the same code path as candidates; only their role differs.
"""
import json
from pathlib import Path
import numpy as np

from .assemble import line_candidates
from .silhouette import contour_points
from .plan import plan_observation_factors, plan_to_world, similarity_from_anchors
from .geometry import cuboid


def build_scene(world, obs_by_view, tracks, parsed, plan_assignment, sim, cfg,
                image_names, roles, scene_id, view_poses=None, pixel_sigma=3.0,
                camera_sigma=(0.05, 0.02)):
    view_poses = view_poses or {v["id"]: v["pose"] for v in world["views"]}
    objects, factors, gt_rows = [], [], []
    gt_ids = {}
    for ti, t in enumerate(tracks):
        if t.get("q0") is None:
            continue
        oid = f"t{ti}"
        objects.append({"id": oid, "category": t["label"], "q": np.asarray(t["q0"], float).tolist()})
        factors.append({"id": f"prior_size:{oid}", "kind": "size_prior", "object": oid,
                        "value": np.asarray(t["q0"], float)[3:6].tolist(),
                        "sigma": cfg.get("size_prior_sigma", 0.18), "role": "mandatory",
                        "source_class": "prior", "confidence": 1.0, "provenance": "depth_box_prior"})
        factors.append({"id": f"floor:{oid}", "kind": "floor", "object": oid, "value": 0.0,
                        "sigma": 0.02, "role": "mandatory", "source_class": "prior",
                        "confidence": 1.0, "provenance": "floor_contact"})
        # ground-truth association is kept ONLY for evaluation, never used above
        centres = [np.asarray(o["q"][:3]) for o in world["objects"]]
        k = int(np.argmin([np.linalg.norm(np.asarray(t["q0"][:3]) - c) for c in centres]))
        gt_ids[oid] = world["objects"][k]["id"]
    views = []
    for vi, (vid, obs) in enumerate(obs_by_view.items()):
        wv = next(v for v in world["views"] if v["id"] == vid)
        role = roles[vi]
        pose_obs = np.asarray(view_poses[vid], float).tolist()
        views.append({"id": vid, "image": image_names[vid], "pose": pose_obs, "K": wv["K"], "role": role})
        factors.append({"id": f"cam:{vid}", "kind": "camera", "view": vid, "role": "mandatory",
                        "value": pose_obs, "sigma": [camera_sigma[0]] * 3 + [camera_sigma[1]] * 3,
                        "source_class": "measurement", "confidence": 1.0, "provenance": "pose_prior"})
    for ti, t in enumerate(tracks):
        oid = f"t{ti}"
        if not any(o["id"] == oid for o in objects):
            continue
        for vid, oi in t["members"].items():
            obs = obs_by_view[vid][oi]
            wv = next(v for v in views if v["id"] == vid)
            role = wv["role"]
            pts = contour_points(obs["mask"], max_points=cfg.get("contour_points", 36))
            if len(pts) < 6:
                continue
            P = np.asarray(obs["points"], float)
            if len(P) > 120:
                P = P[np.linspace(0, len(P) - 1, 120).astype(int)]
            if len(P) >= 20:
                factors.append({"id": f"pts:{vid}:{oid}", "kind": "points", "view": vid, "object": oid,
                                "value": P.tolist(), "sigma": cfg.get("point_sigma", 0.045),
                                "role": role, "source_class": "measurement", "confidence": 1.0,
                                "cost": 1, "provenance": "depth_backprojection"})
            factors.append({"id": f"sil:{vid}:{oid}", "kind": "silhouette", "view": vid, "object": oid,
                            "value": np.asarray(pts).tolist(), "sigma": cfg.get("silhouette_sigma", 4.0),
                            "mode": cfg.get("silhouette_mode", "signed"),
                            "role": role, "source_class": "measurement", "confidence": 1.0,
                            "cost": 1, "provenance": "mask_contour",
                            "mask_area": int(obs["mask"].sum()),
                            "alternatives": [{"object": f"t{j}"} for j in range(len(tracks))
                                             if j != ti and f"t{j}" in {o["id"] for o in objects}][:2]})
    if parsed is not None:
        factors += plan_observation_factors(parsed["furniture"], plan_assignment, sigma_px=3.0,
                                            scale_sigma=cfg.get("plan_scale_sigma", 0.06), parsed=parsed)
    gt = []
    for oid, gid in gt_ids.items():
        go = next(o for o in world["objects"] if o["id"] == gid)
        gt.append({"id": oid, "gt_id": gid, "category": go["category"],
                   "size_m": go["size_m"], "center_m": np.asarray(go["q"][:3]).tolist(),
                   "yaw_rad": float(go["q"][6])})
    # solver parameterises the plan->world similarity, so invert the estimated world->plan map
    anchors = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    dst = plan_to_world(anchors, sim["s"], sim["theta"], np.asarray(sim["t"], float))
    s2, th2, t2 = similarity_from_anchors(anchors, dst)
    raw = {"scene_id": scene_id, "objects": objects, "views": views, "factors": factors,
           "plan_transform": [float(np.log(max(s2, 1e-3))), float(th2), float(t2[0]), float(t2[1])],
           "plan": {"image": image_names.get("plan"), "px_per_m": parsed["px_per_m"] if parsed else None},
           "gt": gt,
           "note": "Synthetic multi-view scene. Factors come from masks/lines/floorplan; GT is eval-only."}
    return raw


def save_scene(raw, root, scene_id=None):
    root = Path(root); root.mkdir(parents=True, exist_ok=True)
    path = root / f"{scene_id or raw['scene_id']}.json"
    path.write_text(json.dumps(raw, indent=2, ensure_ascii=False))
    return path
