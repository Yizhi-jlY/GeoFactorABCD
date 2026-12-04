"""Align overlapping VGGT windows into one coordinate frame using shared RGB views."""
from __future__ import annotations

import argparse
import json
from collections import OrderedDict
from pathlib import Path

import numpy as np


def _fit_similarity(x: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Umeyama similarity mapping column points x -> scale * R * x + t."""
    x = np.asarray(x, dtype=np.float64); y = np.asarray(y, dtype=np.float64)
    mx, my = x.mean(axis=0), y.mean(axis=0)
    xc, yc = x - mx, y - my
    cov = yc.T @ xc / max(len(x), 1)
    U, singular, Vt = np.linalg.svd(cov)
    D = np.eye(3); D[-1, -1] = np.linalg.det(U @ Vt)
    R = U @ D @ Vt
    var = float(np.sum(xc * xc) / max(len(x), 1))
    scale = float(np.sum(singular * np.diag(D)) / max(var, 1e-12))
    t = my - scale * (R @ mx)
    return scale, R, t


def _apply_sim(x: np.ndarray, s: float, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    return (s * (np.asarray(x, dtype=np.float64) @ R.T)) + t


def fit_similarity_ransac(x: np.ndarray, y: np.ndarray, seed: int = 42,
                           iterations: int = 300) -> dict:
    if len(x) != len(y) or len(x) < 20:
        raise ValueError("at least 20 matched 3D pixels are required to align VGGT windows")
    y_extent = np.linalg.norm(np.percentile(y, 95, axis=0) - np.percentile(y, 5, axis=0))
    threshold = max(float(y_extent) * 0.035, 1e-5)
    rng = np.random.default_rng(seed)
    best = np.zeros(len(x), dtype=bool)
    best_res = None
    for _ in range(iterations):
        ids = rng.choice(len(x), 3, replace=False)
        if np.linalg.matrix_rank(x[ids] - x[ids].mean(axis=0)) < 2:
            continue
        try:
            s, R, t = _fit_similarity(x[ids], y[ids])
        except np.linalg.LinAlgError:
            continue
        if not np.isfinite(s) or s <= 0:
            continue
        residual = np.linalg.norm(_apply_sim(x, s, R, t) - y, axis=1)
        inlier = residual <= threshold
        if inlier.sum() > best.sum():
            best, best_res = inlier, residual
    if best.sum() < max(20, int(0.08 * len(x))):
        raise RuntimeError(f"shared-view Sim3 alignment failed: only {best.sum()}/{len(x)} inliers")
    s, R, t = _fit_similarity(x[best], y[best])
    residual = np.linalg.norm(_apply_sim(x, s, R, t) - y, axis=1)
    inlier = residual <= threshold
    if inlier.sum() >= 20:
        s, R, t = _fit_similarity(x[inlier], y[inlier])
        residual = np.linalg.norm(_apply_sim(x, s, R, t) - y, axis=1)
        inlier = residual <= threshold
    return {"scale": float(s), "rotation": R.tolist(), "translation": t.tolist(),
            "threshold_target_units": float(threshold), "n_correspondences": int(len(x)),
            "n_inliers": int(inlier.sum()), "inlier_ratio": float(inlier.mean()),
            "median_residual_target_units": float(np.median(residual[inlier])),
            "p95_residual_target_units": float(np.percentile(residual[inlier], 95)),
            "matrix_direction": "current_chunk_to_already_aligned_room_frame"}


def _shared_points(chunk: dict, aligned: dict, ids: list[str], stride: int = 8) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for obs in ids:
        a = chunk["by_id"][obs]
        b = aligned["by_id"][obs]
        pa, pb = a["world_points"], b["world_points"]
        ca, cb = a["conf"], b["conf"]
        if pa.shape != pb.shape:
            continue
        valid = np.isfinite(pa).all(axis=2) & np.isfinite(pb).all(axis=2)
        valid &= ca >= np.quantile(ca[np.isfinite(ca)], 0.50)
        valid &= cb >= np.quantile(cb[np.isfinite(cb)], 0.50)
        yy, xx = np.mgrid[0:pa.shape[0]:stride, 0:pa.shape[1]:stride]
        take = valid[::stride, ::stride].reshape(-1)
        xa = pa[::stride, ::stride].reshape(-1, 3)[take]
        yb = pb[::stride, ::stride].reshape(-1, 3)[take]
        if len(xa) > 1800:
            choose = np.linspace(0, len(xa) - 1, 1800).astype(int)
            xa, yb = xa[choose], yb[choose]
        if len(xa):
            xs.append(xa); ys.append(yb)
    if not xs:
        return np.empty((0, 3)), np.empty((0, 3))
    return np.concatenate(xs), np.concatenate(ys)


def _load_chunk(path: Path) -> dict:
    z = np.load(path / "geometry_chunk.npz", allow_pickle=False)
    ids = [str(x) for x in z["observation_ids"].tolist()]
    by_id = {}
    for i, obs in enumerate(ids):
        by_id[obs] = {"ext": z["ext"][i].astype(np.float64),
                      "intr": z["intr"][i].astype(np.float64),
                      "depth": z["depth"][i].astype(np.float32),
                      "depth_conf": z["depth_conf"][i].astype(np.float32),
                      "world_points": z["world_points"][i].astype(np.float32),
                      "conf": z["conf"][i].astype(np.float32),
                      "rgb_net": z["rgb_net"][i],
                      "transform": z["transforms"][i].astype(np.float32),
                      "size": z["original_sizes"][i].astype(int)}
    return {"ids": ids, "by_id": by_id, "path": path}


def merge(plan_path: Path, output_path: Path, seed: int = 42) -> dict:
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    chunks = []
    for rec in plan["chunks"]:
        c = _load_chunk(Path(rec["output_dir"]))
        if set(c["ids"]) != set(rec["observation_ids"]):
            raise RuntimeError(f"chunk list differs from plan: {rec['chunk_id']}")
        c["chunk_id"] = rec["chunk_id"]
        chunks.append(c)
    if not chunks:
        raise RuntimeError("no VGGT chunks")
    aligned = {"by_id": {}, "pose_candidates": {}}
    alignments = []
    # First chunk defines the arbitrary common reference frame.
    for obs in chunks[0]["ids"]:
        aligned["by_id"][obs] = chunks[0]["by_id"][obs]
        aligned["pose_candidates"].setdefault(obs, []).append({"chunk_id": chunks[0]["chunk_id"],
                                                               "ext": chunks[0]["by_id"][obs]["ext"],
                                                               "quality": "reference"})
    alignments.append({"chunk_id": chunks[0]["chunk_id"], "status": "reference_identity",
                       "n_views": len(chunks[0]["ids"])})
    remaining = chunks[1:]
    while remaining:
        progress = False
        for c in list(remaining):
            shared = sorted(set(c["ids"]) & set(aligned["by_id"]))
            if not shared:
                continue
            x, y = _shared_points(c, aligned, shared)
            if len(x) < 20:
                continue
            fit = fit_similarity_ransac(x, y, seed=seed + len(alignments))
            s = fit["scale"]; R = np.asarray(fit["rotation"]); t = np.asarray(fit["translation"])
            transformed_chunk = {}
            for obs in c["ids"]:
                d = c["by_id"][obs]
                points = _apply_sim(d["world_points"].reshape(-1, 3), s, R, t).reshape(d["world_points"].shape)
                from geometry_core import camera_to_world
                T = camera_to_world(d["ext"])
                Tref = np.eye(4)
                Tref[:3, :3] = R @ T[:3, :3]
                Tref[:3, 3] = _apply_sim(T[:3, 3][None, :], s, R, t)[0]
                ext_ref = np.linalg.inv(Tref)[:3, :4]
                transformed_chunk[obs] = {**d, "world_points": points.astype(np.float32),
                                          "ext": ext_ref, "chunk_id": c["chunk_id"]}
                aligned["pose_candidates"].setdefault(obs, []).append({"chunk_id": c["chunk_id"],
                                                                      "ext": ext_ref,
                                                                      "quality": "overlap_aligned"})
            for obs, d in transformed_chunk.items():
                if obs not in aligned["by_id"]:
                    aligned["by_id"][obs] = d
            alignments.append({"chunk_id": c["chunk_id"], "status": "aligned",
                               "shared_observation_ids": shared, **fit})
            remaining.remove(c)
            progress = True
        if not progress:
            unaligned = [c["chunk_id"] for c in remaining]
            raise RuntimeError(f"cannot connect VGGT windows into one world frame: {unaligned}")

    # One entry per camera. Overlap poses are retained as consistency evidence; the first
    # accepted pose remains the exported pose to avoid hidden averaging assumptions.
    ids = list(dict.fromkeys(obs for c in chunks for obs in c["ids"]))
    master = [aligned["by_id"][obs] for obs in ids]
    out = Path(output_path); out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "geometry.npz",
                        ext=np.stack([d["ext"] for d in master]).astype(np.float32),
                        intr=np.stack([d["intr"] for d in master]).astype(np.float32),
                        depth=np.stack([d["depth"] for d in master]).astype(np.float16),
                        depth_conf=np.stack([d["depth_conf"] for d in master]).astype(np.float16),
                        world_points=np.stack([d["world_points"] for d in master]).astype(np.float16),
                        conf=np.stack([d["conf"] for d in master]).astype(np.float16),
                        rgb_net=np.stack([d["rgb_net"] for d in master]),
                        observation_ids=np.asarray(ids),
                        transforms=np.stack([d["transform"] for d in master]).astype(np.float32),
                        original_sizes=np.stack([d["size"] for d in master]).astype(np.int32))
    metadata = {"n_observations": len(ids), "n_chunks": len(chunks), "alignment_graph": alignments,
                "camera_pose_candidates": {k: [{"chunk_id": x["chunk_id"],
                                                 "ext": x["ext"].tolist()} for x in v]
                                           for k, v in aligned["pose_candidates"].items()},
                "world_frame": "single VGGT arbitrary-scale room frame; chunks Sim3-aligned by shared image world-point maps",
                "exported_ext_convention": "world_to_camera [R|t]",
                "ground_truth_used": False,
                "unaligned_chunks": []}
    (out / "chunk_alignment.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2),
                                                encoding="utf-8")
    (out / "observation_ids.json").write_text(json.dumps(ids, ensure_ascii=False, indent=2),
                                                encoding="utf-8")
    return metadata


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    result = merge(args.plan, args.out)
    print(f"merged_views={result['n_observations']} chunks={result['n_chunks']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
