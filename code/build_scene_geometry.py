"""Fuse VGGT world points, RGB and UniDepth evidence into one audited room frame."""
from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

import numpy as np

from geometry_core import (PadTransform, camera_to_world, estimate_floor_frame,
                           estimate_global_scale, intrinsics_network_to_original,
                           pad_transform, transform_points_world_to_room,
                           transform_pose_world_to_room, transform_depth_to_network,
                           transform_mask_to_network,
                           world_to_camera, project, original_to_network_xy)


def _write_rgb_ply(path: Path, xyz: np.ndarray, rgb: np.ndarray) -> None:
    xyz = np.asarray(xyz, dtype=np.float32); rgb = np.asarray(rgb, dtype=np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(b"ply\nformat binary_little_endian 1.0\n")
        f.write(f"element vertex {len(xyz)}\n".encode())
        f.write(b"property float x\nproperty float y\nproperty float z\n")
        f.write(b"property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
        rec = np.empty(len(xyz), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                                        ("r", "u1"), ("g", "u1"), ("b", "u1")])
        rec["x"], rec["y"], rec["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
        rec["r"], rec["g"], rec["b"] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
        f.write(rec.tobytes())


def _voxel_average(xyz: np.ndarray, rgb: np.ndarray, voxel: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    key = np.floor(xyz / max(voxel, 1e-9)).astype(np.int64)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    n = int(inv.max()) + 1 if len(inv) else 0
    sums = np.zeros((n, 6), dtype=np.float64)
    np.add.at(sums[:, :3], inv, xyz)
    np.add.at(sums[:, 3:], inv, rgb)
    count = np.bincount(inv, minlength=n).astype(np.float64)
    return ((sums[:, :3] / count[:, None]).astype(np.float32),
            (sums[:, 3:] / count[:, None]).clip(0, 255).astype(np.uint8),
            count.astype(np.int32))


def _skew(t: np.ndarray) -> np.ndarray:
    x, y, z = np.asarray(t, dtype=np.float64)
    return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]], dtype=np.float64)


def _fundamental_from_poses(ext1: np.ndarray, ext2: np.ndarray,
                            K1: np.ndarray, K2: np.ndarray) -> np.ndarray:
    ext1=np.asarray(ext1,dtype=np.float64)
    ext2=np.asarray(ext2,dtype=np.float64)
    R1, t1 = ext1[:, :3], ext1[:, 3]
    R2, t2 = ext2[:, :3], ext2[:, 3]
    R21 = R2 @ R1.T
    t21 = t2 - R21 @ t1
    E = _skew(t21) @ R21
    return np.linalg.inv(K2).T @ E @ np.linalg.inv(K1)


def _sampson_errors(F: np.ndarray, x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
    a = np.concatenate([x1, np.ones((len(x1), 1))], axis=1)
    b = np.concatenate([x2, np.ones((len(x2), 1))], axis=1)
    Fa = a @ F.T; Ftb = b @ F
    num = np.sum(b * Fa, axis=1) ** 2
    den = Fa[:, 0] ** 2 + Fa[:, 1] ** 2 + Ftb[:, 0] ** 2 + Ftb[:, 1] ** 2
    return np.sqrt(num / np.maximum(den, 1e-12))


def _sample_world_map(world_points: np.ndarray, transform: PadTransform,
                      xy_original: np.ndarray) -> np.ndarray:
    from geometry_core import original_to_network_xy
    xy = original_to_network_xy(xy_original, transform)
    ix = np.rint(xy[:, 0]).astype(int); iy = np.rint(xy[:, 1]).astype(int)
    ok = (ix >= 0) & (iy >= 0) & (ix < world_points.shape[1]) & (iy < world_points.shape[0])
    out = np.full((len(xy), 3), np.nan, dtype=np.float64)
    out[ok] = world_points[iy[ok], ix[ok]]
    return out


def refine_camera_poses_with_tracks(ext_initial: np.ndarray, K_original: np.ndarray,
                                    world_points: np.ndarray, transforms: list[PadTransform],
                                    observation_ids: list[str], tracks_path: Path,
                                    seed: int = 42) -> tuple[np.ndarray, list[dict]]:
    """Robust PnP refinement against shared VGGT 3D points from RGB feature tracks."""
    import cv2
    cv2.setRNGSeed(int(seed))
    id_to_i={x:i for i,x in enumerate(observation_ids)}
    pairs=[]
    if tracks_path.is_file():
        with tracks_path.open(encoding="utf-8-sig",newline="") as f:
            pairs=list(csv.DictReader(f))
    matches_by_view={x:[] for x in observation_ids}
    for r in pairs:
        if r.get("fundamental_ransac_inlier","").lower() not in {"true","1"}: continue
        a,b=r["source_observation_id"],r["target_observation_id"]
        if a not in id_to_i or b not in id_to_i: continue
        pa=np.array([[float(r["source_x_px"]),float(r["source_y_px"])]])
        pb=np.array([[float(r["target_x_px"]),float(r["target_y_px"])]])
        # For each camera, use 3D points from the other frame and its matched 2D pixel.
        matches_by_view[b].append((a,pa[0],pb[0]))
        matches_by_view[a].append((b,pb[0],pa[0]))
    ext=ext_initial.copy()
    result=[]
    all_points=world_points.reshape(-1,3)
    all_points=all_points[np.isfinite(all_points).all(axis=1)]
    scene_diag=float(np.linalg.norm(np.percentile(all_points,95,axis=0)-np.percentile(all_points,5,axis=0))) if len(all_points) else 1.0
    for obs,i in id_to_i.items():
        rows=matches_by_view[obs]
        if len(rows)>5000:
            picks=np.linspace(0,len(rows)-1,5000).astype(int);rows=[rows[j] for j in picks]
        obj3=[];img2=[]
        for other,xy_other,xy_current in rows:
            j=id_to_i[other]
            pts3=_sample_world_map(world_points[j],transforms[j],xy_other[None,:])[0]
            if not np.isfinite(pts3).all(): continue
            obj3.append(pts3);img2.append(xy_current)
        if len(obj3)<12:
            result.append({"observation_id":obs,"status":"not_refined",
                           "reason":"fewer_than_12_cross_view_3d2d_tracks","n_correspondences":len(obj3)})
            continue
        obj3=np.asarray(obj3,dtype=np.float32);img2=np.asarray(img2,dtype=np.float32)
        def reproj_error(ext_now):
            uv=project(world_to_camera(obj3,ext_now),K_original[i])
            e=np.linalg.norm(uv-img2,axis=1);e=e[np.isfinite(e)]
            return {"median":float(np.median(e)),"p95":float(np.percentile(e,95))} if len(e) else {"median":None,"p95":None}
        before=reproj_error(ext[i])
        rvec,_=cv2.Rodrigues(ext[i][:,:3])
        tvec=ext[i][:,3].reshape(3,1).astype(np.float64)
        try:
            ok,rvec,tvec,inliers=cv2.solvePnPRansac(
                obj3,img2,K_original[i].astype(np.float64),None,rvec,tvec,True,
                iterationsCount=700,reprojectionError=3.5,confidence=0.999,flags=cv2.SOLVEPNP_ITERATIVE)
        except cv2.error as exc:
            result.append({"observation_id":obs,"status":"not_refined","reason":str(exc)[:200],
                           "n_correspondences":len(obj3),"reprojection_before":before})
            continue
        if not ok or inliers is None or len(inliers)<12:
            result.append({"observation_id":obs,"status":"not_refined","reason":"PnP RANSAC did not find 12 inliers",
                           "n_correspondences":len(obj3),"reprojection_before":before})
            continue
        ids=inliers.reshape(-1)
        try:
            rvec,tvec=cv2.solvePnPRefineLM(obj3[ids],img2[ids],K_original[i].astype(np.float64),None,rvec,tvec)
        except cv2.error:
            pass
        R,_=cv2.Rodrigues(rvec)
        refined=np.concatenate([R,tvec.reshape(3,1)],axis=1)
        after=reproj_error(refined)
        old=camera_to_world(ext[i]);new=camera_to_world(refined)
        center_delta=float(np.linalg.norm(new[:3,3]-old[:3,3]))
        Rdelta=R@ext[i][:,:3].T
        rot_delta=float(np.degrees(np.arccos(np.clip((np.trace(Rdelta)-1)/2,-1,1))))
        improvement=(before["median"] is not None and after["median"] is not None and
                     after["median"]<before["median"]*0.98)
        guard=bool(improvement and len(ids)>=12 and len(ids)/len(obj3)>=0.15 and
                   center_delta<=0.25*max(scene_diag,1e-6) and rot_delta<=20.0)
        if guard: ext[i]=refined
        result.append({"observation_id":obs,"status":"refined" if guard else "guard_rejected",
                       "n_correspondences":int(len(obj3)),"n_ransac_inliers":int(len(ids)),
                       "inlier_ratio":float(len(ids)/len(obj3)),"reprojection_before":before,
                       "reprojection_after_candidate":after,"center_delta_vggt_units":center_delta,
                       "rotation_delta_deg":rot_delta,"applied":guard,
                       "guard":"robust reprojection improvement + inlier ratio + pose-delta bound"})
    return ext,result


def build(geometry_path: Path, image_list: Path, depth_root: Path,
          feature_tracks: Path, out_dir: Path, sam_root: Path | None = None,
          qwen_root: Path | None = None, seed: int = 42) -> dict:
    case_config_path = image_list.resolve().parent / "inference_config.yaml"
    case_config = {}
    if case_config_path.is_file():
        try:
            import yaml
            case_config = yaml.safe_load(case_config_path.read_text(encoding="utf-8")) or {}
        except Exception:
            case_config = {}
    room_id = str(case_config.get("room_id") or "R01")
    room_type = str(case_config.get("room_type") or "office")
    case_id = str(case_config.get("case_id") or room_id)
    z = np.load(geometry_path, allow_pickle=False)
    ids = [str(x) for x in z["observation_ids"].tolist()]
    rows = {r["observation_id"]: r for r in csv.DictReader(image_list.open(encoding="utf-8-sig", newline=""))}
    if set(ids) != set(rows):
        raise RuntimeError(f"geometry/image list mismatch: geometry={len(ids)} list={len(rows)}")
    ext_initial = z["ext"].astype(np.float64)
    ext = ext_initial.copy(); Knet = z["intr"].astype(np.float64)
    world = z["world_points"].astype(np.float32); conf = z["conf"].astype(np.float32)
    rgb_net = z["rgb_net"]
    transforms = [pad_transform(int(z["original_sizes"][i, 0]), int(z["original_sizes"][i, 1]))
                  for i in range(len(ids))]
    Korig = np.stack([intrinsics_network_to_original(Knet[i], transforms[i]) for i in range(len(ids))])
    ext, pose_refinement = refine_camera_poses_with_tracks(ext_initial, Korig, world, transforms,
                                                           ids, feature_tracks, seed=seed)
    c2w = [camera_to_world(ext[i]) for i in range(len(ids))]
    uni_net, vggt_camera_depth, conf_fit = [], [], []
    camera_depth_maps = [world_to_camera(world[i].reshape(-1, 3), ext[i]).reshape(world[i].shape)[..., 2]
                         for i in range(len(ids))]
    for i, obs in enumerate(ids):
        stem = Path(rows[obs]["normalized_path"]).stem
        dpath = depth_root / "depth" / f"{stem}.npz"
        if not dpath.is_file():
            continue
        data = np.load(dpath, allow_pickle=False)
        d = data["depth"].astype(np.float32)
        dnet = transform_depth_to_network(d, transforms[i])
        uni_net.append(dnet); vggt_camera_depth.append(camera_depth_maps[i]); conf_fit.append(conf[i])
    if len(uni_net) == len(ids):
        scale = estimate_global_scale(vggt_camera_depth, uni_net, conf_fit, seed=seed)
    else:
        scale = {"scale": None, "status": "not_identifiable",
                 "reason": f"UniDepth maps available for {len(uni_net)}/{len(ids)} views",
                 "n_views": len(uni_net), "ground_truth_used": False}
    floor_exclusions=[]
    for i,obs in enumerate(ids):
        exclude=None
        if sam_root is not None and qwen_root is not None:
            stem=Path(rows[obs]["normalized_path"]).stem
            mpath=sam_root/"masks"/f"{stem}.npz"
            qpath=qwen_root/f"{stem}.json"
            if mpath.is_file() and mpath.stat().st_size>0 and qpath.is_file():
                masks=np.load(mpath,allow_pickle=False)["masks"]
                exclude=np.zeros(world[i].shape[:2],dtype=bool)
                for mask in masks:
                    exclude |= transform_mask_to_network(mask,transforms[i])
        floor_exclusions.append(exclude)
    floor = estimate_floor_frame(list(world), list(conf), transforms, c2w, seed=seed,
                                 exclude_masks=floor_exclusions)
    floor.update({"room_id": room_id, "room_type": room_type, "case_id": case_id})
    if floor.get("status") == "candidate_floor_aligned":
        origin = np.asarray(floor["origin_world_vggt"], dtype=np.float64)
        Rwr = np.asarray(floor["R_world_to_room"], dtype=np.float64)
        up_status = "candidate_floor_plane"
    else:
        # Keep the VGGT frame but do not claim a vertical/H axis when floor evidence fails.
        origin = np.zeros(3, dtype=np.float64); Rwr = np.eye(3, dtype=np.float64)
        up_status = "unreliable"
    scale_value = scale.get("scale")
    scale_reliable = (scale.get("confidence") == "medium" and
                      scale.get("status") == "metric_model_prior_unverified")
    apply_scale = float(scale_value) if scale_reliable and scale_value is not None else 1.0
    if scale_value is not None:
        ci = scale.get("camera_bootstrap_scale_ci95", [None, None])
        if ci[0] is None or ci[1] is None or ci[0] <= 0:
            scale_reliable = False; apply_scale = 1.0
        elif (ci[1] - ci[0]) / max(scale_value, 1e-9) > 0.45:
            scale_reliable = False; apply_scale = 1.0
    local_points = []
    camera_poses = []
    for i, obs in enumerate(ids):
        p = transform_points_world_to_room(world[i].reshape(-1, 3), origin, Rwr).reshape(world[i].shape)
        p *= apply_scale
        local_points.append(p)
        T = transform_pose_world_to_room(c2w[i], origin, Rwr)
        T[:3, 3] *= apply_scale
        ext_room = np.linalg.inv(T)[:3, :4]
        camera_poses.append({"observation_id": obs, "image": rows[obs]["normalized_path"],
                             "source_kind": rows[obs]["source_kind"],
                             "source_video": rows[obs]["source_video"],
                             "timestamp_ms": (float(rows[obs]["timestamp_ms"])
                                              if rows[obs]["timestamp_ms"] else None),
                             "intrinsics_network_518": Knet[i].tolist(),
                             "intrinsics_original_px": Korig[i].tolist(),
                             "ext_world_to_camera_room": ext_room.tolist(),
                             "camera_to_world_room": T.tolist(),
                             "camera_center_room": T[:3, 3].tolist(),
                             "pose_source": "VGGT joint-window prediction + shared-image Sim3 + guarded local-feature PnP",
                             "feature_pnp_refinement": next((x for x in pose_refinement if x["observation_id"] == obs),
                                                             {"status": "not_refined"}),
                             "units": "metres" if scale_reliable else "VGGT arbitrary units"})

    # RGB point fusion: sample only valid content pixels and retain observed surfaces.
    cloud_points, cloud_rgb, cloud_view = [], [], []
    for i, obs in enumerate(ids):
        tr = transforms[i]
        content = np.zeros(conf[i].shape, dtype=bool)
        content[tr.pad_top:tr.pad_top + tr.resized_height,
                tr.pad_left:tr.pad_left + tr.resized_width] = True
        finite_conf = np.isfinite(conf[i])
        if not finite_conf.any():
            continue
        finite = np.isfinite(local_points[i]).all(axis=2) & finite_conf & content
        finite &= conf[i] >= np.quantile(conf[i][finite_conf], 0.45)
        finite &= camera_depth_maps[i] > 1e-5
        yy, xx = np.mgrid[0:conf[i].shape[0]:2, 0:conf[i].shape[1]:2]
        take = finite[::2, ::2]
        p = local_points[i][::2, ::2][take]
        c = rgb_net[i][::2, ::2][take]
        if len(p):
            cloud_points.append(p); cloud_rgb.append(c)
            cloud_view.extend([obs] * len(p))
    if cloud_points:
        pts = np.concatenate(cloud_points).astype(np.float64)
        colors = np.concatenate(cloud_rgb).astype(np.uint8)
        extent = np.linalg.norm(np.percentile(pts, 95, axis=0) - np.percentile(pts, 5, axis=0))
        voxel = 0.02 if scale_reliable else max(extent * 0.003, 1e-5)
        pts_f, rgb_f, point_counts = _voxel_average(pts, colors, voxel)
    else:
        pts_f = np.empty((0, 3), np.float32); rgb_f = np.empty((0, 3), np.uint8)
        point_counts = np.empty(0, np.int32); voxel = None
    if len(pts_f):
        room_lo=np.percentile(pts_f,[2],axis=0)[0]
        room_hi=np.percentile(pts_f,[98],axis=0)[0]
        room_extent={"X":float(room_hi[0]-room_lo[0]),"Y":float(room_hi[1]-room_lo[1]),
                     "Z":float(room_hi[2]-room_lo[2]),"center":((room_hi+room_lo)/2).tolist(),
                     "quantiles":[0.02,0.98],"units":"m" if scale_reliable else "VGGT units",
                     "status":"observed_point_cloud_extent_lower_bound",
                     "uncertainty":"room boundaries may be cropped or unobserved; no measurement anchors used"}
    else:
        room_extent={"X":None,"Y":None,"Z":None,"center":None,
                     "status":"not_observable","units":"m" if scale_reliable else "VGGT units"}
    out_dir.mkdir(parents=True, exist_ok=True)
    chunk_aligned_geometry=out_dir/"geometry_vggt_chunk_aligned.npz"
    if not chunk_aligned_geometry.exists():
        shutil.copy2(geometry_path,chunk_aligned_geometry)
    np.savez_compressed(geometry_path,
                        ext=ext.astype(np.float32),ext_vggt_initial=ext_initial.astype(np.float32),
                        intr=z["intr"],depth=z["depth"],depth_conf=z["depth_conf"],
                        world_points=z["world_points"],conf=z["conf"],rgb_net=z["rgb_net"],
                        observation_ids=z["observation_ids"],transforms=z["transforms"],
                        original_sizes=z["original_sizes"])
    _write_rgb_ply(out_dir / "room_cloud_rgb.ply", pts_f, rgb_f)
    np.savez_compressed(out_dir / "room_cloud_aux.npz", xyz=pts_f, rgb=rgb_f,
                        voxel_point_count=point_counts)

    # Camera pose and point-map consistency from shared frame data.
    camera_consistency = []
    chunk_meta_path = geometry_path.parent / "chunk_alignment.json"
    if chunk_meta_path.is_file():
        cm = json.loads(chunk_meta_path.read_text(encoding="utf-8"))
        for obs, candidates in cm.get("camera_pose_candidates", {}).items():
            if len(candidates) < 2:
                continue
            centers, rotations = [], []
            for candidate in candidates:
                Tc = camera_to_world(np.asarray(candidate["ext"], dtype=np.float64))
                Tc_room = transform_pose_world_to_room(Tc, origin, Rwr)
                centers.append(Tc_room[:3, 3] * apply_scale)
                rotations.append(Tc_room[:3, :3])
            center_d = [float(np.linalg.norm(centers[i] - centers[0])) for i in range(1, len(centers))]
            rot_d = []
            for R in rotations[1:]:
                cosang = np.clip((np.trace(rotations[0].T @ R) - 1) / 2, -1, 1)
                rot_d.append(float(np.degrees(np.arccos(cosang))))
            camera_consistency.append({"observation_id": obs, "candidate_count": len(candidates),
                                      "center_delta": center_d,
                                      "center_delta_units": "m" if scale_reliable else "VGGT units",
                                      "rotation_delta_deg": rot_d})

    feature_summary = []
    tracks_by_pair = {}
    if feature_tracks.is_file():
        for r in csv.DictReader(feature_tracks.open(encoding="utf-8-sig", newline="")):
            if r.get("fundamental_ransac_inlier", "").lower() not in {"true", "1"}:
                continue
            key = (r["source_observation_id"], r["target_observation_id"])
            tracks_by_pair.setdefault(key, []).append(r)
        for (a, b), tracks in tracks_by_pair.items():
            ia, ib = ids.index(a), ids.index(b)
            xy1 = np.array([[float(r["source_x_px"]), float(r["source_y_px"])] for r in tracks])
            xy2 = np.array([[float(r["target_x_px"]), float(r["target_y_px"])] for r in tracks])
            F_pose = _fundamental_from_poses(camera_poses[ia]["ext_world_to_camera_room"],
                                             camera_poses[ib]["ext_world_to_camera_room"],
                                             Korig[ia], Korig[ib])
            epi = _sampson_errors(F_pose, xy1, xy2)
            p1 = _sample_world_map(world[ia], transforms[ia], xy1)
            p2 = _sample_world_map(world[ib], transforms[ib], xy2)
            d = np.linalg.norm(p1 - p2, axis=1)
            d = d[np.isfinite(d)]
            feature_summary.append({"source_observation_id": a, "target_observation_id": b,
                                    "n_fundamental_inliers": len(tracks),
                                    "pose_sampson_median_px": float(np.median(epi)),
                                    "pose_sampson_p95_px": float(np.percentile(epi, 95)),
                                    "cross_view_worldpoint_residual_median": float(np.median(d) * apply_scale) if len(d) else None,
                                    "cross_view_worldpoint_residual_p95": float(np.percentile(d, 95) * apply_scale) if len(d) else None,
                                    "registration_units": "m" if scale_reliable else "VGGT units"})
    (out_dir / "camera_pose_refinement.json").write_text(json.dumps({
            "method": "RANSAC PnP from cross-view ORB/Fundamental inlier tracks and VGGT world points",
            "n_views_refined": sum(x.get("applied", False) for x in pose_refinement),
            "n_views_total": len(ids), "results": pose_refinement, "ground_truth_used": False},
            ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "camera_poses.json").write_text(json.dumps({"coordinate_frame": f"{room_id}, X/Y horizontal, Z up",
            "scale_status": scale.get("status"), "scale_confidence": scale.get("confidence"),
            "scale_source": scale.get("scale_source"),
            "pose_refinement_method": "cross-view feature-track PnP with independent robust guard",
            "poses": camera_poses}, ensure_ascii=False, indent=2),
            encoding="utf-8")
    (out_dir / "camera_trajectory.csv").write_text(
        "observation_id,source_kind,source_video,timestamp_ms,x,y,z,units\n" + "\n".join(
            f"{p['observation_id']},{p['source_kind']},{p['source_video']},{p['timestamp_ms']},{p['camera_center_room'][0]},{p['camera_center_room'][1]},{p['camera_center_room'][2]},{'m' if scale_reliable else 'VGGT_units'}"
            for p in camera_poses) + "\n", encoding="utf-8")
    scale["metric_labels_enabled"] = bool(scale_reliable)
    scale["metric_label_rule"] = "only medium between-view consistency and relative 95% CI width <= 45%; else relative units"
    (out_dir / "scale_estimate.json").write_text(json.dumps(scale, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "room_frame.json").write_text(json.dumps(floor, ensure_ascii=False, indent=2), encoding="utf-8")
    room = {"room_id": room_id, "room_type": room_type, "case_id": case_id,
            "coordinate_frame": "X/Y horizontal, Z up; origin on candidate floor plane when detected",
            "scale_status": "metric_model_prior_unverified" if scale_reliable else "not_metric_identifiable",
            "units": "metres (model prior, unverified)" if scale_reliable else "VGGT arbitrary units",
            "n_camera_views": len(ids), "n_rgb_points_after_voxel_fusion": len(pts_f),
            "room_extent_horizontal_vertical": room_extent,
            "rgb_color_source": "original RGB mapped by saved VGGT pad transforms",
            "surface_status": "partial observed surfaces only; no unobserved wall/furniture surfaces synthesized",
            "voxel_size": voxel, "floor_axis_status": up_status,
            "floor_plane_residual": floor.get("plane_residual_median_vggt_units"),
            "feature_pair_count": len(feature_summary),
            "camera_pose_refinement": {"n_views_refined": sum(x.get("applied", False) for x in pose_refinement),
                                       "n_views_total": len(ids),
                                       "source": "cross-view local feature tracks + VGGT world points",
                                       "ground_truth_used": False},
            "camera_pose_consistency": camera_consistency,
            "feature_geometry_residuals": feature_summary,
            "room_width_length_constraints": "not used: sealed Ground Truth policy",
            "mesh_status": "not generated unless later completeness/quality gate passes",
            "ground_truth_used": False}
    (out_dir / "room_reconstruction.json").write_text(json.dumps(room, ensure_ascii=False, indent=2),
                                                         encoding="utf-8")
    np.savez_compressed(out_dir / "geometry_room_frame.npz",
                        ext=np.stack([p["ext_world_to_camera_room"] for p in camera_poses]).astype(np.float32),
                        ext_initial=ext_initial.astype(np.float32),
                        intr_network=Knet.astype(np.float32), intr_original=Korig.astype(np.float32),
                        depth=np.stack(camera_depth_maps).astype(np.float16),
                        conf=conf.astype(np.float16), transforms=np.stack(
                            [t.affine_original_to_network for t in transforms]).astype(np.float32),
                        original_sizes=np.asarray([[t.original_width,t.original_height] for t in transforms],
                                                  dtype=np.int32),
                        observation_ids=np.asarray(ids))
    summary = {"scale": scale, "floor": floor, "n_points": int(len(pts_f)),
               "n_views": len(ids), "n_feature_pairs": len(feature_summary),
               "n_camera_overlap_checks": len(camera_consistency)}
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--geometry", type=Path, required=True)
    ap.add_argument("--image-list", type=Path, required=True)
    ap.add_argument("--depth-root", type=Path, required=True)
    ap.add_argument("--feature-tracks", type=Path, required=True)
    ap.add_argument("--sam3", type=Path, default=None)
    ap.add_argument("--qwen", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    result = build(args.geometry, args.image_list, args.depth_root,
                   args.feature_tracks, args.out, args.sam3, args.qwen)
    print(json.dumps({"n_views": result["n_views"], "n_points": result["n_points"],
                      "scale_status": result["scale"].get("status"),
                      "scale_confidence": result["scale"].get("confidence")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
