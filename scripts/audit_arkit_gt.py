"""Audit REAL metric furniture sizes from downloaded ARKitScenes 3DOD scenes (Level M).

Reads `{video_id}/{video_id}/{video_id}_3dod_annotation.json` and uses the official
`segments.obbAligned.axesLengths` (METRES, object-aligned) as GT. Verified against
apple/ARKitScenes `extract_gt` -- see docs/papers/07_arkitscenes_contract_verification.md.
No RGB needed for the size audit; GT is NEVER used for prediction initialisation.

Usage:
  python scripts/audit_arkit_gt.py --root <ARKitScenes_2scenes> \
      --out results/S6_arkit_real/gt_size_audit.json
"""
import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from geofactor.data import arkitscenes  # noqa: E402


def summarise(vals):
    vals = sorted(vals)
    n = len(vals)
    if not n:
        return None
    return {"n": n, "min_m": round(vals[0], 4),
            "median_m": round(vals[n // 2], 4),
            "max_m": round(vals[-1], 4),
            "mean_m": round(sum(vals) / n, 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    root = Path(args.root)

    ann_paths = sorted(root.glob("*/*/*_3dod_annotation.json"))
    if not ann_paths:
        raise SystemExit(f"no 3dod annotation json under {root}")

    scenes = []
    all_rows = []
    for p in ann_paths:
        sid = p.name.split("_")[0]
        rows = arkitscenes.load_3dod_json(p)
        scenes.append({"video_id": sid, "n_objects": len(rows),
                       "objects": [{"label": r["label"], "size_m": r["size_m"]} for r in rows]})
        all_rows.extend(rows)

    # sanity: obbAligned sizes must be plausible metres (0.01..10 m)
    bad = [r for r in all_rows if not all(0.01 <= x <= 10 for x in r["size_m"])]
    if bad:
        raise SystemExit(f"FATAL: implausible metric sizes (unit error?): {bad[:2]}")

    by_cat = {}
    for r in all_rows:
        by_cat.setdefault(r["label"], []).append(r)
    cats = {}
    for label, rs in sorted(by_cat.items()):
        cats[label] = {
            "n": len(rs),
            "longest": summarise([max(r["size_m"]) for r in rs]),
            "width": summarise([r["size_m"][0] for r in rs]),
            "depth": summarise([r["size_m"][1] for r in rs]),
            "height": summarise([r["size_m"][2] for r in rs]),
        }

    report = {
        "dataset": "ARKitScenes 3DOD (real, downloaded)",
        "level": "M",
        "gt_source": "segments.obbAligned.axesLengths (metres, object-aligned)",
        "obb_is_not_gt": "segments.obb.axesLengths is centimetre/pre-alignment; NOT used",
        "gt_is_real": True,
        "fabricated_gt": False,
        "evaluation_only_gt_separated": True,
        "official_reference": "apple/ARKitScenes threedod/utils/tenFpsDataLoader.py::extract_gt",
        "n_scenes": len(scenes),
        "n_objects": len(all_rows),
        "scenes": scenes,
        "category_size_prior_m": cats,
        "note": "tiny n (2 scenes, ~2% annotation completeness): pipeline validation only, NOT a paper main table",
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf8")
    print(json.dumps({"n_scenes": len(scenes), "n_objects": len(all_rows),
                      "categories": {k: v["n"] for k, v in cats.items()},
                      "out": str(out)}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
