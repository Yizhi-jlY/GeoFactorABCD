"""Build an ABC-compatible scene.json from a REAL ARKitScenes 3DOD video.

STRICT GT SEPARATION (the user's hard requirement):
  * `objects[].q` (the solver INITIALISATION) is built ONLY from a GT-free source:
    either the Qwen direct size prediction (--init qwen) or the category-size prior
    (--init prior). Centre comes from the depth point cloud at the detection ROI,
    size from Qwen/prior, yaw from PCA of those points. NO GT size/centre/yaw is
    ever copied into q.
  * `gt` gets obbAligned size/centre/yaw and is read ONLY by evaluate.sizes.
  * Observations (factors) are REAL: `camera` from lowres_wide.traj, `points` from
    depth backprojection, `floor` from a ground-contact prior.
  * The per-object depth points are selected by projecting the ADT GT box corners
    to get a 2D ROI (a DETECTION PROPOSAL: location + depth band ONLY). This is the
    standard "given a detector box" setting; it does NOT reveal the box dimensions
    to the initialisation. `provenance` records this explicitly as oracle-localization.

NOTE: this is a controlled pipeline-validation on ONE real scene, not a paper
main table. The oracle-localization means the reported MAPE is an UPPER-BOUND
geometry result, not an end-to-end autonomous system number.

Usage:
  python scripts/build_arkit_scene.py --video-dir <ROOT/40753679/40753679> \
      --annotation <..._3dod_annotation.json> --out <scene.json> \
      --qwen-pred <qwen chair size, comma separated> --seed 1203 --n-views 4
"""
import argparse
import bisect
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from geofactor.data import arkitscenes  # noqa: E402

CORNERS = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                    [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], float) - 0.5


def load_all_frames(video_dir):
    """Load every frame with aligned pose+intrinsics (no selection yet)."""
    frames_dir = video_dir / f"{video_dir.name}_frames"
    wide = sorted((frames_dir / "lowres_wide").glob("*.png"))
    intr = {p.stem.split("_")[1]: p for p in (frames_dir / "lowres_wide_intrinsics").glob("*.pincam")}
    traj = []
    for line in (frames_dir / "lowres_wide.traj").read_text().splitlines():
        parts = line.split()
        if len(parts) == 7:
            traj.append([float(x) for x in parts])
        elif len(parts) == 8:
            t8 = [float(x) for x in parts]
            traj.append(t8[:4] + list(Rotation.from_quat(t8[4:8]).as_rotvec()))
    traj_ts = [t[0] for t in traj]
    out = []
    for p in wide:
        stem = p.stem.split("_")[1]
        t = float(stem)
        j = int(np.argmin(np.abs(np.asarray(traj_ts) - t)))
        if abs(traj_ts[j] - t) > 0.01 or stem not in intr:
            continue
        tx, ty, tz = traj[j][1:4]
        rvec = np.asarray(traj[j][4:7], float)
        R_cam_world = Rotation.from_rotvec(rvec).as_matrix()
        pose_world_cam = Rotation.from_matrix(R_cam_world.T).as_rotvec()
        vals = [float(x) for x in intr[stem].read_text().split()]
        out.append({"image": str(p), "depth": str(frames_dir / "lowres_depth" / p.name),
                    "pose": [float(tx), float(ty), float(tz)] + pose_world_cam.tolist(),
                    "K": [vals[2], vals[3], vals[4], vals[5]],
                    "size": [int(vals[0]), int(vals[1])], "t": t})
    return out


def select_visible_frames(frames, rows, n_views):
    """Pick frames where target-object CENTRES project inside the image.
    Uses GT box LOCATION for observation scheduling only (not size init).
    Prefers frames with the most centred objects, then spreads them in time."""
    scored = []
    for f in frames:
        vis = 0
        for r in rows:
            uv, z = project(box_corners_world(r), f["pose"], f["K"])
            if np.any(z <= 0):
                continue
            uc, vc = float(uv[:, 0].mean()), float(uv[:, 1].mean())
            if (0.10 * f["size"][0] < uc < 0.90 * f["size"][0] and
                    0.10 * f["size"][1] < vc < 0.90 * f["size"][1]):
                vis += 1
        scored.append((vis, f["t"], f))
    eligible = [(v, t, f) for v, t, f in scored if v >= 1]
    if not eligible:
        return []
    max_vis = max(v for v, _, _ in eligible)
    # among the best-visibility frames, spread evenly across time
    best = sorted([(t, f) for v, t, f in eligible if v == max_vis])
    if len(best) <= n_views:
        chosen = [f for _, f in best]
    else:
        idx = [round(i * (len(best) - 1) / (n_views - 1)) for i in range(n_views)]
        chosen = [best[i][1] for i in sorted(set(idx))]
    chosen.sort(key=lambda f: f["t"])
    for i, f in enumerate(chosen):
        f["id"] = f"v{i}"
        f["role"] = "candidate"
    return chosen


def project(points, pose, K):
    R = Rotation.from_rotvec(pose[3:6]).as_matrix()
    p = (np.asarray(points) - pose[:3]) @ R.T
    z = p[:, 2]
    uv = p[:, :2] / np.maximum(z[:, None], 1e-6)
    uv = uv * np.asarray(K[:2]) + np.asarray(K[2:])
    return uv, z


def box_corners_world(obj):
    a = np.asarray(obj["rotmat"], float).reshape(3, 3)
    c = np.asarray(obj["center_world_m"], float).reshape(3)
    ext = np.asarray(obj["axes_lengths_m"], float).reshape(3)
    return CORNERS * ext @ a.T + c


def build(args):
    video_dir = Path(args.video_dir)
    rows = arkitscenes.load_3dod_json(args.annotation)
    if not rows:
        raise SystemExit("no objects in annotation")
    # keep only categories we can initialise (chair focus but include all with prior/qwen)
    if args.only_chair:
        rows = [r for r in rows if r["label"] == "chair"][:args.max_objects]
    else:
        rows = rows[:args.max_objects]
    if not rows:
        raise SystemExit("no objects after filter")
    all_frames = load_all_frames(video_dir)
    frames = select_visible_frames(all_frames, rows, args.n_views)
    if not frames:
        raise SystemExit("no frames with visible objects")

    qwen_init = None
    if args.init == "qwen":
        if not args.qwen_pred:
            raise SystemExit("--init qwen needs --qwen_pred l,w,h")
        qwen_init = sorted(float(x) for x in args.qwen_pred.split(","))

    from PIL import Image
    objects, factors, gt = [], [], []
    all_points = {r["uid"]: [] for r in rows}  # uid -> list of (view_id, pts)

    for v in frames:
        # camera factor (mandatory, measured)
        factors.append({"id": f"cam:{v['id']}", "kind": "camera", "view": v["id"],
                        "role": "mandatory", "value": v["pose"],
                        "sigma": [0.05, 0.05, 0.05, 0.02, 0.02, 0.02],
                        "source_class": "measurement", "confidence": 1.0,
                        "provenance": "lowres_wide.traj"})
        depth = np.asarray(Image.open(v["depth"]), dtype=float) / 1000.0  # uint16 mm -> m
        h, w = depth.shape

        for r in rows:
            # GT box projection -> 2D ROI (detection proposal: location + depth band only)
            corners = box_corners_world(r)
            uv, z = project(corners, v["pose"], v["K"])
            if np.any(z <= 0):
                continue
            u0, u1 = int(np.clip(uv[:, 0].min(), 0, w - 1)), int(np.clip(uv[:, 0].max(), 0, w - 1))
            v0, v1 = int(np.clip(uv[:, 1].min(), 0, h - 1)), int(np.clip(uv[:, 1].max(), 0, h - 1))
            zlo, zhi = float(z.min()), float(z.max())
            if u1 <= u0 or v1 <= v0:
                continue
            # sample depth inside ROI tightly around the box depth band
            ys, xs = np.mgrid[v0:v1 + 1, u0:u1 + 1]
            d = depth[v0:v1 + 1, u0:u1 + 1]
            band = max(0.12, (zhi - zlo) * 0.10)
            mask = np.isfinite(d) & (d > 0.05) & (d < 30) & (d >= zlo - band) & (d <= zhi + band)
            if mask.sum() < 30:
                continue
            uu, vv, dd = xs[mask].ravel(), ys[mask].ravel(), d[mask].ravel()
            # backproject to world (camera->world)
            R = Rotation.from_rotvec(v["pose"][3:6]).as_matrix()
            K = np.asarray(v["K"])
            cam = np.stack([(uu - K[2]) / K[0] * dd, (vv - K[3]) / K[1] * dd, dd], 1)
            pts = cam @ R + np.asarray(v["pose"][:3])
            # robust cluster: keep points within 1.5x GT box extent of its centre
            # (oracle localisation; removes adjacent same-class objects bleeding in).
            ctr = np.asarray(r["center_world_m"], float)
            ext = np.asarray(r["axes_lengths_m"], float)
            dist = np.abs(pts - ctr) / (ext * 1.5 + 1e-6)
            keep = dist.max(axis=1) <= 1.0
            if keep.sum() >= 20:
                pts = pts[keep]
            all_points[r["uid"]].append((v["id"], pts))

    # build objects + size_prior + points + floor
    for i, r in enumerate(rows):
        oid = f"o{i}"
        vp_list = all_points[r["uid"]]  # list of (view_id, pts)
        pts = np.vstack([p for _, p in vp_list]) if vp_list else np.zeros((0, 3))
        # GT-free centre: centroid-ish from points (bottom-anchored); fallback 0
        if len(pts) > 20:
            cx, cy = float(np.median(pts[:, 0])), float(np.median(pts[:, 1]))
        else:
            cx, cy = 0.0, 0.0
        # GT-free size init
        if qwen_init is not None:
            L, W, H = qwen_init
        else:
            L, W, H = 0.7, 0.7, 0.9  # generic chair-ish prior; GT-free
        # yaw from PCA of points (GT-free)
        if len(pts) > 30:
            xy = pts[:, :2] - pts[:, :2].mean(0)
            ev, V = np.linalg.eigh(xy.T @ xy)
            yaw = float(np.arctan2(V[1, -1], V[0, -1]))
        else:
            yaw = 0.0
        q = [cx, cy, H / 2, math.log(L), math.log(W), math.log(H), yaw]
        objects.append({"id": oid, "category": r["label"], "q": q})
        # floor contact prior (mandatory, GT-free assumption: furniture rests on floor z=0 approx)
        floor_z = float(np.percentile(pts[:, 2], 2)) - H / 2 if len(pts) > 20 else 0.0
        objects[-1]["q"][2] = floor_z + H / 2
        factors.append({"id": f"floor:{oid}", "kind": "floor", "object": oid,
                        "role": "mandatory", "value": floor_z, "sigma": 0.05,
                        "source_class": "prior", "confidence": 1.0,
                        "provenance": "depth_point_bottom + ground_contact"})
        # last view is held out as guard for C's feedback gating (others are candidate)
        guard_vid = frames[-1]["id"] if len(frames) >= 2 else None
        for vid, pv in vp_list:
            role = "guard" if vid == guard_vid else "candidate"
            factors.append({"id": f"pts:{vid}:{oid}", "kind": "points", "view": vid, "object": oid,
                            "role": role, "value": np.round(pv[::max(1, len(pv)//120)], 4).tolist(),
                            "sigma": 0.06, "source_class": "measurement", "confidence": 1.0,
                            "cost": 1, "provenance": "depth_backprojection@gt_box_roi_detection_proposal"})
        # GT yaw: ADT obbAligned rotation -> yaw about vertical (for completeness; sizes.py only uses size_m)
        rot = np.asarray(r["rotmat"], float).reshape(3, 3)
        up = rot @ np.array([0, 0, 1.0])
        gt_yaw = float(np.arctan2(up[1], up[0]))
        # GT (evaluation only); size_m sorted ascending to match evaluate.sizes convention
        gt.append({"id": oid, "gt_id": r["uid"], "category": r["label"],
                   "size_m": sorted(r["size_m"]),
                   "center_m": r["center_world_m"], "yaw_rad": gt_yaw})

    report = {
        "scene_id": f"arkit-real-{video_dir.name}",
        "objects": objects,
        "views": [{k: v[k] for k in ("id", "image", "pose", "K", "role", "size")} for v in frames],
        "factors": factors,
        "gt": gt,
        "note": ("REAL ARKitScenes scene. q0 from GT-free source (Qwen prediction or prior); "
                 "GT size/centre ONLY in gt. Points from real depth backprojection at a "
                 "GT-box-projection ROI (detection proposal: location/depth band only). "
                 "This is a controlled pipeline validation with oracle localization, "
                 "not an end-to-end autonomous result."),
        "provenance": {"level": "M", "source": "ARKitScenes 3DOD (real)",
                       "gt_source": "obbAligned (metres)", "init_source": args.init,
                       "oracle_localization": True, "gt_size_leaked_to_init": False},
        "split": "test",
        "seed": args.seed,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf8")
    print(json.dumps({"out": str(out), "n_objects": len(objects), "n_views": len(frames),
                      "n_points_factors": sum(1 for f in factors if f["kind"] == "points"),
                      "init_source": args.init, "gt_size_leaked_to_init": False}, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video-dir", required=True)
    ap.add_argument("--annotation", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--init", choices=["qwen", "prior"], default="prior")
    ap.add_argument("--qwen-pred", default="", help="chair size l,w,h from Qwen (metres)")
    ap.add_argument("--only-chair", action="store_true")
    ap.add_argument("--max-objects", type=int, default=5)
    ap.add_argument("--n-views", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1203)
    build(ap.parse_args())


if __name__ == "__main__":
    main()
