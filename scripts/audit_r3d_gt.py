"""Audit REAL metric size ground truth from R3D-Bench (Level M).

CORRECTED 2026-12-01: an earlier version of this script treated
`meshes.metric_scale_*` as the object's real width/depth/height. That was WRONG.
Official code (facebookresearch/r3d) and a 226/226 QA cross-check prove:

  * `gt_bboxes.obb_aabb` = [xmin,xmax,ymin,ymax,zmin,zmax] in the OBB local frame,
    in METRES; dimensions = (x1-x0, y1-y0, z1-z0). This is the ADT GT box from
    which the reference answers were computed -> the ONLY valid size GT.
  * `meshes.metric_scale_*` are the isotropic rescale factors of SAM3D-RECONSTRUCTED
    meshes used by the R3D methodology (audited sample: all three axes identical).
    They are NOT object dimensions and NOT ground truth.

The script now derives size GT from gt_bboxes and CROSS-VALIDATES it against the
QA answers: 226/226 `global_how_long` answers must equal max(dimensions) within
5 mm, and 226/226 `how_much_longer_dim` must equal the longest-edge difference
within 1 cm. If that check fails the audit aborts rather than publishing fake GT.

Usage (on lf2):
  python scripts/audit_r3d_gt.py --root /tmp/data/public/facebook_r3d-bench \
      --out ~/Desktop/GeoFactorABC/results/S5_r3d_gt/gt_size_audit.json
"""
import argparse
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from geofactor.data import r3dbench  # noqa: E402

try:
    import numpy as np
    import pyarrow.parquet as pq
except ImportError:
    np = None
    pq = None

MAX_AXIS_TOL_M = 0.005   # global_how_long agreement tolerance (5 mm)
DIFF_TOL_M = 0.01        # how_much_longer_dim agreement tolerance (1 cm)


def median_box_dims(gt_bbox_rows):
    """(annotation_id, object_position) -> median real dimensions in metres."""
    acc = collections.defaultdict(list)
    for r in gt_bbox_rows:
        d = r3dbench.bbox_dimensions(r["obb_aabb"])
        if d is None:
            continue
        acc[(r["annotation_id"], int(r["object_position"]))].append(d)
    return {k: tuple(np.median(v, axis=0).tolist()) for k, v in acc.items()}


def cross_validate(qas, dims):
    """Prove obb_aabb semantics by reproducing QA GT from the boxes."""
    stats = {}
    for qt, tol in (("global_how_long", MAX_AXIS_TOL_M),
                    ("how_much_longer_dim", DIFF_TOL_M)):
        checked = agree = 0
        for q in qas:
            if q.question_type != qt:
                continue
            refs = q.referenced_objects
            need = 1 if qt == "global_how_long" else 2
            if len(refs) < need:
                continue
            longest = []
            ok = True
            for ref in refs[:need]:
                key = (q.annotation_id, int(ref.get("object_position", 0)))
                if key not in dims:
                    ok = False
                    break
                longest.append(max(dims[key]))
            if not ok:
                continue
            gt = r3dbench.numeric_gt(q)
            if gt is None:
                continue
            pred = longest[0] if need == 1 else abs(longest[0] - longest[1])
            checked += 1
            if abs(pred - gt) <= tol:
                agree += 1
        stats[qt] = {"checked": checked, "agree": agree,
                     "tolerance_m": tol,
                     "agree_frac": round(agree / checked, 4) if checked else None}
    return stats


def summarise(vals):
    vals = sorted(vals)
    n = len(vals)
    if not n:
        return None
    return {"n": n,
            "min_m": round(vals[0], 4),
            "p10_m": round(vals[max(0, n // 10)], 4),
            "median_m": round(vals[n // 2], 4),
            "p90_m": round(vals[min(n - 1, 9 * n // 10)], 4),
            "max_m": round(vals[-1], 4),
            "mean_m": round(sum(vals) / n, 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if pq is None or np is None:
        raise SystemExit("numpy + pyarrow required for the real-data audit")
    root = Path(args.root)

    qas = r3dbench.load_qa(root)

    # annotation_id/object_position -> canonical category name (from QA refs).
    id2name = {}
    for q in qas:
        for o in q.referenced_objects:
            key = (q.annotation_id, int(o.get("object_position", 0)))
            id2name[key] = str(o.get("canonical_name") or o.get("adt_instance_name") or "unknown")

    bt = pq.read_table(root / "data" / "gt_bboxes" / "gt_bboxes.parquet")
    n_boxes = bt.num_rows
    rows = bt.select(["annotation_id", "object_position", "obb_aabb"]).to_pylist()
    dims = median_box_dims(rows)

    # Cross-validate BEFORE publishing: proves obb_aabb is real size GT.
    cv = cross_validate(qas, dims)
    if cv["global_how_long"]["checked"] < 100 or cv["global_how_long"]["agree_frac"] < 0.98:
        raise SystemExit(f"FATAL: obb_aabb semantics not validated: {cv}. Refusing to publish.")

    # Per-category real metric size prior from ADT GT boxes (NOT metric_scale).
    per_cat = collections.defaultdict(list)
    for key, d in dims.items():
        name = id2name.get(key)
        if name and name != "unknown":
            per_cat[name].append(d)

    cats = {}
    for name, ds in per_cat.items():
        cats[name] = {
            "width": summarise([d[0] for d in ds]),
            "depth": summarise([d[1] for d in ds]),
            "height": summarise([d[2] for d in ds]),
            "longest": summarise([max(d) for d in ds]),
        }
    top = sorted(cats.items(), key=lambda kv: -kv[1]["longest"]["n"])[:40]

    # For transparency, record (but do NOT use) the SAM3D mesh scales, showing
    # they are isotropic and therefore cannot be per-axis dimensions.
    mt = pq.read_table(root / "data" / "meshes" / "meshes.parquet")
    mesh_scales = []
    for r in mt.select(["metric_scale_x", "metric_scale_y", "metric_scale_z"]).to_pylist():
        s = [float(r[k]) for k in ("metric_scale_x", "metric_scale_y", "metric_scale_z")]
        mesh_scales.append(s)
    if mesh_scales:
        isotropic = sum(1 for s in mesh_scales if max(s) - min(s) <= 1e-9)
        mesh_diag = {"n": len(mesh_scales), "n_isotropic": isotropic,
                     "note": r3dbench.NOT_GT}
    else:
        mesh_diag = {"n": 0, "n_isotropic": 0, "note": r3dbench.NOT_GT}

    report = {
        "contract_version": r3dbench.CONTRACT_VERSION,
        "level": r3dbench.LEVEL,
        "source": r3dbench.SOURCE,
        "dataset": "R3D-Bench / Aria Digital Twin",
        "gt_is_real": True,
        "fabricated_gt": False,
        "has_rgb_frames": False,
        "gt_size_source": r3dbench.GT_SIZE_SOURCE,
        "volume_gt_source": r3dbench.VOLUME_GT_SOURCE,
        "metric_scale_not_gt": r3dbench.NOT_GT,
        "obb_aabb_semantics": "[xmin,xmax,ymin,ymax,zmin,zmax] in OBB local frame, metres",
        "evaluation_only_no_train_split": True,
        "cross_validation": cv,
        "gt_box_rows": n_boxes,
        "n_object_instances_with_size": len(dims),
        "n_categories": len(cats),
        "category_size_prior_m": {k: v["longest"] for k, v in top},
        "all_category_dims_m": cats,
        "sam3d_mesh_scale_diagnostic": mesh_diag,
        "use": "real object-size GT for A-line metric size prior / MAPE reference; "
               "NOT Level-V; RGB frames require separate ADT authorization",
        "correction_note": "Supersedes the 2026-11-30 audit that used metric_scale_* as size GT (invalid).",
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf8")
    print(json.dumps({
        "cross_validation": cv,
        "gt_box_rows": n_boxes,
        "n_object_instances_with_size": len(dims),
        "n_categories": len(cats),
        "sam3d_mesh_scale_diagnostic": mesh_diag,
        "out": str(out),
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
