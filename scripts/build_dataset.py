"""Build the controlled multi-view dataset used by P1."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from geofactor import scene_builder  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/p0.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--train", type=int, default=12)
    ap.add_argument("--val", type=int, default=6)
    ap.add_argument("--test", type=int, default=10)
    ap.add_argument("--n-objects", type=int, default=3)
    ap.add_argument("--n-views", type=int, default=4)
    ap.add_argument("--swap-errors", type=int, default=0)
    ap.add_argument("--merge-prob", type=float, default=0.0)
    ap.add_argument("--mask-dropout", type=float, default=0.0)
    ap.add_argument("--start-seed", type=int, default=1000)
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    cfg["n_objects"] = args.n_objects
    out = Path(args.out)
    manifest = {"config": cfg, "splits": {}}
    base = args.start_seed
    for split, n in (("train", args.train), ("val", args.val), ("test", args.test)):
        rows = []
        for i in range(n):
            seed = base + i
            raw = scene_builder.build(seed, out / split / f"s{seed}", cfg, n_objects=args.n_objects,
                                      n_views=args.n_views, split=split,
                                      merge_prob=args.merge_prob, mask_dropout=args.mask_dropout,
                                      inject_swap_errors=args.swap_errors if split == "test" else 0)
            rows.append({"seed": seed, "dir": str(out / split / f"s{seed}"), "objects": len(raw["objects"]),
                         "factors": len(raw["factors"])})
        base += 100
        manifest["splits"][split] = rows
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps({k: len(v) for k, v in manifest["splits"].items()}))


if __name__ == "__main__":
    main()
