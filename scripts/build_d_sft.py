"""D SFT data from train-split renderer labels (train only; guard/test never used)."""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from geofactor.sketch.contract import minimal_prompt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ds = Path(a.dataset); manifest = json.loads((ds / "manifest.json").read_text())
    rows = []
    for s in manifest["splits"]["train"]:
        d = Path(s["dir"]); raw = json.loads((d / "scene.json").read_text(encoding="utf8"))
        if raw.get("split") != "train":
            raise ValueError("train-only")
        objs = {o["id"] for o in raw["objects"]}
        for v in raw["views"]:
            if v.get("role") != "candidate":
                continue
            gt = (raw.get("gt_views") or {}).get(v["id"])
            if not gt:
                continue
            doc = {"view_id": v["id"], "width": v["size"][0], "height": v["size"][1],
                   "coordinate_system": "original_pixel_xy", "objects": []}
            for o in gt["objects"]:
                pts = [{"corner": p["corner"], "xy": p["xy"],
                        "visibility": "visible" if p["visible"] else "occluded",
                        "confidence": 1.0} for p in o["points"]]
                doc["objects"].append({"id": o["id"], "points": pts, "edges": []})
            rows.append({"images": [(d / v["image"]).as_posix()], "split": "train",
                         "prompt": minimal_prompt(v["id"], v["size"][0], v["size"][1], objs),
                         "target": doc})
    Path(a.out).write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows))
    print(len(rows), "rows ->", a.out)


if __name__ == "__main__":
    main()
