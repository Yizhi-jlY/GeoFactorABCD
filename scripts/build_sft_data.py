"""Build train-only JSONL for the B-label / D-sketch SFT from renderer labels."""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="train")
    a = ap.parse_args()
    ds = Path(a.dataset); manifest = json.loads((ds / "manifest.json").read_text())
    rows = []
    for s in manifest["splits"][a.split]:
        d = Path(s["dir"]); raw = json.loads((d / "scene.json").read_text(encoding="utf8"))
        if raw.get("split") != "train":
            raise ValueError("only train scenes may be used for SFT targets")
        views = [v["id"] for v in raw["views"] if v["role"] == "candidate"]
        images = [str((d / v["image"]).as_posix()) for v in raw["views"] if v["id"] in views]
        cands = [f for f in raw["factors"] if f["role"] == "candidate"]
        labels = [{"factor_id": f["id"], "visibility": "visible", "confidence": 1.0, "alternative": None}
                  for f in cands]
        rows.append({"images": images, "split": "train", "images_rel": [v["image"] for v in raw["views"]],
                     "prompt": "List the visibility of each candidate observation as JSON with a labels array.",
                     "target": {"labels": labels}})
    Path(a.out).write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows))
    print(len(rows), "rows ->", a.out)


if __name__ == "__main__":
    main()
