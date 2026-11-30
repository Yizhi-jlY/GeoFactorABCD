"""Extract CV-Bench images from the parquet using the JSONL ``filename`` verbatim.

The dataset's bundled build_img.py writes ``img/2D/000010.png`` style names that
do NOT match the JSONL paths (``img/2D/count/ade20k_10.png``), so it cannot be
used. This script reads the parquet's own ``filename`` column and writes each
image to exactly that relative path, then verifies 1:1 coverage with the JSONL.
"""
import hashlib
import io
import json
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image

ROOT = Path("/tmp/data/CV-Bench")
PAIRS = [("test_2d.parquet", "test_2d.jsonl"), ("test_3d.parquet", "test_3d.jsonl")]


def main():
    report = {"root": str(ROOT), "pairs": []}
    for parquet, jsonl in PAIRS:
        expected = {json.loads(line)["filename"].replace("\\/", "/")
                    for line in (ROOT / jsonl).read_text(encoding="utf8").splitlines()
                    if line.strip()}
        table = pq.read_table(ROOT / parquet, columns=["filename", "image"])
        seen = set()
        for fn, img in zip(table["filename"].to_pylist(), table["image"].to_pylist()):
            fn = str(fn).replace("\\/", "/")
            if fn not in expected:
                raise ValueError(f"parquet filename not in JSONL: {fn}")
            dest = ROOT / fn
            dest.parent.mkdir(parents=True, exist_ok=True)
            fmt = "JPEG" if dest.suffix.lower() in (".jpg", ".jpeg") else "PNG"
            with Image.open(io.BytesIO(img["bytes"])) as im:
                im.convert("RGB").save(dest, format=fmt)
            seen.add(fn)
        missing = expected - seen
        if missing:
            raise ValueError(f"{len(missing)} JSONL images missing from {parquet}: "
                             f"{sorted(missing)[:3]}")
        digest = hashlib.sha256((ROOT / parquet).read_bytes()).hexdigest()
        entry = {"parquet": parquet, "sha256": digest, "jsonl": jsonl,
                 "n_jsonl": len(expected), "n_written": len(seen),
                 "coverage_ok": not missing}
        report["pairs"].append(entry)
        print(json.dumps(entry), flush=True)
    (ROOT / "extract_manifest.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print("CVBENCH_IMAGES_DONE", report, flush=True)


if __name__ == "__main__":
    main()
