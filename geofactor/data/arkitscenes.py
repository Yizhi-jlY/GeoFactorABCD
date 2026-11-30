"""ARKitScenes 3DOD adapter.

Two annotation representations are supported:

1. `*_3dod_annotation.json` (the REAL downloaded format, verified 2026-12-01 against
   official `apple/ARKitScenes` code `threedod/benchmark_scripts/utils/tenFpsDataLoader.py::
   extract_gt`): each object's `segments.obbAligned` gives `axesLengths` in METRES
   (the true full-size object extent), `centroid` (world, metres) and `normalizedAxes`
   (3x3 rotation). The official evaluator uses **obbAligned**, NOT `obb` (which is the
   pre-alignment, centimetre-scale, different axis order box). See
   `load_3dod_json` and `docs/papers/07_arkitscenes_contract_verification.md`.
2. legacy per-video CSV with 8 world corners (kept for backward compatibility).

Only RGB (and optional depth) may enter inference; the box corners/sizes are GT for
evaluation and MUST NOT be used to initialise the solver (`scene_from_annotations`
enforces this via `init_q`).
"""
import csv
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

COLUMN_ALIASES = {
    "video_id": ("video_id", "visit_id", "scene_id"),
    "frame": ("frame", "timestamp", "frame_id"),
    "label": ("label", "category", "class"),
    "object_id": ("object_id", "instance_id", "uid"),
}


def _pick(row, key):
    for name in COLUMN_ALIASES.get(key, (key,)):
        if name in row and row[name] not in ("", None):
            return row[name]
    raise KeyError(f"missing column for {key}; got {sorted(row)}")


def q_from_world_corners(corners):
    """8 corners (any order) in metres -> q = [centre, log(L,W,H), yaw] (z-up)."""
    c = np.asarray(corners, float).reshape(8, 3)
    centre = c.mean(0)
    local = c - centre
    # principal horizontal axes; heights from the z spread
    xy = local[:, :2]
    cov = xy.T @ xy / len(xy)
    w, V = np.linalg.eigh(cov)
    yaw = float(np.arctan2(V[1, -1], V[0, -1]))
    R = np.array([[np.cos(yaw), np.sin(yaw)], [-np.sin(yaw), np.cos(yaw)]])
    loc = xy @ R.T
    L = float(loc[:, 0].max() - loc[:, 0].min())
    W = float(loc[:, 1].max() - loc[:, 1].min())
    H = float(local[:, 2].max() - local[:, 2].min())
    if min(L, W, H) <= 1e-3:
        raise ValueError("degenerate box")
    return np.r_[centre, np.log([L, W, H]), yaw]


def quaternion_to_pose(t, quat_xyzw):
    """ARKit trajectory (translation + quaternion) -> our [C, rotvec] world->camera."""
    R = Rotation.from_quat(quat_xyzw).as_matrix()      # camera->world in ARKit
    return np.r_[np.asarray(t, float), Rotation.from_matrix(R.T).as_rotvec()]


def load_annotations(csv_path):
    """Read a 3DOD CSV; returns rows with parsed label / object id / corner matrix."""
    rows = []
    with open(csv_path, encoding="utf8", newline="") as f:
        for raw in csv.DictReader(f):
            col_names = [f"{p}_{i}" for p in ("corner_x", "corner_y", "corner_z") for i in range(8)] + \
                        [f"{p}{i}" for p in ("x", "y", "z") for i in range(8)]
            corners = None
            for prefix in ("world_corners_", "corners_world_", "obb_corners_"):
                cand = [f"{prefix}{ax}{i}" for i in range(8) for ax in ("x", "y", "z")]
                if all(c in raw for c in cand):
                    corners = np.array([[float(raw[f"{prefix}x{i}"]), float(raw[f"{prefix}y{i}"]),
                                         float(raw[f"{prefix}z{i}"])] for i in range(8)])
                    break
            if corners is None:
                raise ValueError("annotation row lacks 8 world corners; "
                                 f"expected world_corners_x0..z7, got {sorted(raw)[:8]}...")
            rows.append({"video_id": _pick(raw, "video_id"), "frame": _pick(raw, "frame"),
                         "label": _pick(raw, "label"), "object_id": _pick(raw, "object_id"),
                         "corners": corners})
    return rows


def load_trajectory(path):
    """`lowres_wide.traj` rows: timestamp, tx,ty,tz, qx,qy,qz,qw."""
    out = {}
    with open(path, encoding="utf8") as f:
        for line in f:
            parts = line.split()
            if len(parts) != 8:
                continue
            t = [float(x) for x in parts]
            out[f"{t[0]:.3f}"] = quaternion_to_pose(t[1:4], t[4:8]).tolist()
    return out


def load_3dod_json(annotation_path):
    """Load real 3DOD JSON -> rows compatible with q_from_world_corners + GT sizes.

    Uses `segments.obbAligned` (METRES, object-aligned) exactly as the official
    `extract_gt` does. `obb` (centimetre, pre-alignment) is NOT used for GT size.
    Returns a list of dicts: {label, object_id, uid, size_m (sorted L<=W<=H order
    preserved per official axis order), center_world_m, corners_world, rotmat,
    axes_lengths_m}. Corners are built as centre +/- half-extents along the three
    normalizedAxes columns (world coordinates), matching `compute_box_3d`.
    """
    with open(annotation_path, encoding="utf8") as f:
        data = json.load(f)
    rows = []
    for d in data.get("data", []):
        seg = d.get("segments") or {}
        obb = seg.get("obbAligned")
        if not obb:
            continue
        axes = np.asarray(obb["axesLengths"], dtype=float).reshape(3)      # metres
        center = np.asarray(obb["centroid"], dtype=float).reshape(1, 3)    # world, metres
        rot = np.asarray(obb["normalizedAxes"], dtype=float).reshape(3, 3)
        if not (np.all(np.isfinite(axes)) and np.all(axes > 0)):
            continue
        # 8 corners: centre + (±L/2, ±W/2, ±H/2) @ rot  (rows = local axes)
        ext = np.array([[1, 1, 1], [1, 1, -1], [1, -1, 1], [1, -1, -1],
                        [-1, 1, 1], [-1, 1, -1], [-1, -1, 1], [-1, -1, -1]], float)
        corners = center + 0.5 * ext * axes @ rot
        rows.append({
            "label": str(d.get("label", "unknown")),
            "object_id": str(d.get("uid", "")),
            "uid": str(d.get("uid", "")),
            "size_m": sorted(axes.tolist()),
            "axes_lengths_m": axes.tolist(),
            "center_world_m": center.reshape(3).tolist(),
            "corners_world": corners.tolist(),
            "rotmat": rot.tolist(),
        })
    return rows


def size_prior_from_3dod(rows):
    """Per-category real metric size prior (longest edge, metres) from 3DOD GT."""
    import collections
    per = collections.defaultdict(list)
    for r in rows:
        per[r["label"]].append(max(r["size_m"]))
    return {k: {"n": len(v), "median_m": float(np.median(v)),
                "min_m": float(min(v)), "max_m": float(max(v))}
            for k, v in sorted(per.items())}


def scene_from_annotations(rows, video_id, K, image_dir, pose_by_frame, frame_index=None,
                          init_q=None, depth_dir=None):
    """Build a scene JSON for one frame from real annotations.

    Contract that prevents GT leakage:
      * the camera pose MUST come from `lowres_wide.traj` (`pose_by_frame`); a placeholder
        pose is refused rather than silently filled with zeros;
      * `objects[].q` is an *estimate* and may only be supplied through `init_q`; it is never
        derived from the GT corners. Without `init_q` no object state is emitted, so a
        downstream solver cannot accidentally start at the answer;
      * GT corners/sizes only appear under `gt`, which the runner uses for evaluation.
    """
    sel = [r for r in rows if str(r["video_id"]) == str(video_id)]
    if not sel:
        raise ValueError(f"no annotations for video {video_id}")
    frames = sorted({r["frame"] for r in sel})
    frame = frames[0] if frame_index is None else frame_index
    sel = [r for r in sel if r["frame"] == frame]
    if str(frame) not in {str(k) for k in pose_by_frame}:
        raise ValueError(f"no trajectory pose for frame {frame}; refusing to use a placeholder pose")
    pose = np.asarray(pose_by_frame[str(frame)], float)
    if pose.shape != (6,) or not np.all(np.isfinite(pose)):
        raise ValueError("pose must be 6 finite values [C, rotvec]")

    objects, gt = [], []
    init_q = init_q or {}
    for i, r in enumerate(sel):
        q_gt = q_from_world_corners(r["corners"])
        oid = f"o{i}"
        gt.append({"id": oid, "gt_id": str(r["object_id"]), "category": r["label"],
                   "size_m": np.exp(q_gt[3:6]).tolist(), "center_m": q_gt[:3].tolist(),
                   "yaw_rad": float(q_gt[6])})
        if oid in init_q:
            objects.append({"id": oid, "category": r["label"], "q": list(map(float, init_q[oid]))})
    view = {"id": "v0", "image": f"{video_id}_{frame}.jpg", "pose": pose.tolist(),
            "K": list(K), "role": "test"}
    note = ("ARKitScenes 3DOD. Pose from lowres_wide.traj. q must come from a perception "
            "stage (init_q); GT only under `gt`.")
    if not objects:
        note += " No initialisation supplied: solver cannot run until a perception stage fills q."
    return {"scene_id": f"arkit-{video_id}-{frame}", "objects": objects, "views": [view],
            "factors": [], "gt": gt, "note": note}
