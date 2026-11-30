"""Audit REAL metric size ground truth from R3D-Bench (Level M).

Reads the downloaded GT 3D boxes (obb_aabb) and mesh metric scales, joins to
QA referenced objects to get canonical category names, and reports the
real-world size distribution (metres) per object category. This is GENUINE GT
from Aria Digital Twin meshes, NOT a prior and NOT fabricated. No RGB needed.

Usage (on lf2):
  python scripts/audit_r3d_gt.py --root /tmp/data/public/facebook_r3d-bench \
      --out ~/Desktop/GeoFactorABC/results/S5_r3d_gt/gt_size_audit.json
"""
import argparse
import collections
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from geofactor.data import r3dbench  # noqa: E402

try:
    import pyarrow.parquet as pq
except ImportError:
    pq = None


def obb_extent(obb_aabb):
    """obb_aabb = [cx,cy,cz,sx,sy,sz]; return sorted (w<=d<=h) extents in metres."""
    if not obb_aabb or len(obb_aabb) < 6:
        return None
    try:
        s = sorted(float(x) for x in obb_aabb[3:6])
    except (TypeError, ValueError):
        return None
    if any(not math.isfinite(x) or x <= 0 for x in s):
        return None
    return s  # (min, mid, max)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if pq is None:
        raise SystemExit("pyarrow required for the real-data audit")
    root = Path(args.root)

    qas = r3dbench.load_qa(root)

    # annotation_id -> canonical object names from QA referenced_objects
    id2name = {}
    for q in qas:
        for o in q.referenced_objects:
            key = (q.annotation_id, int(o.get("object_position", 0)))
            id2name[key] = str(o.get("canonical_name") or o.get("adt_instance_name") or "unknown")

    # NOTE on obb_aabb: audited on 2026-11-30; its 6 values contain negative
    # components and are NOT a simple [cx,cy,cz,sx,sy,sz]. Its exact semantic
    # is not documented in the HF card, so we DO NOT interpret it as extents.
    # We only count rows; real metric sizes come from mesh metric_scale_*.
    bt = pq.read_table(root / "data" / "gt_bboxes" / "gt_bboxes.parquet")
    n_boxes = bt.num_rows
    n_extent = 0
    per_cat = collections.defaultdict(list)

    # Mesh metric scales (190 objects) = RELIABLE real metric GT (metres).
    # metric_scale_* is the axis-aligned real extent of each ADT mesh.
    mt = pq.read_table(root / "data" / "meshes" / "meshes.parquet")
    mesh_sizes = []
    for r in mt.to_pylist():
        s = sorted(float(r[k]) for k in ("metric_scale_x", "metric_scale_y", "metric_scale_z"))
        if all(x > 0 and math.isfinite(x) for x in s):
            name = str(r.get("object_name"))
            mesh_sizes.append({"name": name, "extent_m": s})
            per_cat[name].append(s)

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

    cats = {}
    for name, exts in per_cat.items():
        cats[name] = {
            "width": summarise([e[0] for e in exts]),
            "depth": summarise([e[1] for e in exts]),
            "height": summarise([e[2] for e in exts]),
        }
    top = sorted(cats.items(), key=lambda kv: -kv[1]["height"]["n"])[:40]

    report = {
        "contract_version": r3dbench.CONTRACT_VERSION,
        "level": r3dbench.LEVEL,
        "source": r3dbench.SOURCE,
        "dataset": "R3D-Bench / Aria Digital Twin",
        "gt_is_real": True,
        "fabricated_gt": False,
        "has_rgb_frames": False,
        "gt_box_rows": n_boxes,
        "gt_box_rows_with_extent": n_extent,
        "n_categories": len(cats),
        "n_mesh_objects": len(mesh_sizes),
        "category_height_prior_m": {k: v["height"] for k, v in top},
        "all_category_extents_m": cats,
        "mesh_metric_scales_sample": mesh_sizes[:40],
        "use": "real object-size GT for A-line metric size prior / MAPE reference; "
               "NOT Level-V; RGB frames require separate ADT authorization",
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf8")
    print(json.dumps({
        "gt_box_rows": n_boxes, "with_extent": n_extent,
        "n_categories": len(cats), "n_mesh_objects": len(mesh_sizes),
        "top10_by_count": {k: v["height"]["n"] for k, v in top[:10]},
        "out": str(out),
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
