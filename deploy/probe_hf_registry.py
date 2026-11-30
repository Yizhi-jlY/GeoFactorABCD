#!/usr/bin/env python3
"""Read-only probe of Hugging Face registry facts for docs/BASELINE_REGISTRY.md.

Only records facts returned by the HF Hub REST API: HTTP status, canonical id,
gated/private flags, license metadata, file count and total bytes. It does NOT
download weights or data, and it does NOT assert that any model/dataset has been
run or verified. Every row in the registry must cite this file or a command log.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_IDS = [
    ("dataset", "nyu-visionx/CV-Bench"),
    ("dataset", "nyu-visionx/VSI-Bench"),
    ("dataset", "MLL-Lab/MindCube"),
    ("dataset", "3dlg-hcvc/ReVSI"),
    ("dataset", "haoningwu/SpatialScore"),
    ("dataset", "haoningwu/SpatialCorpus"),
    ("dataset", "PointArena/pointarena-data"),
    ("model", "Qwen/Qwen-Image-2.1"),
    ("model", "Qwen/Qwen-Image-2.1-Turbo"),
    ("model", "Qwen/Qwen-Image-Edit-2511"),
    ("model", "Qwen/Qwen-Image-2512"),
    ("model", "Qwen/Qwen3-VL-4B-Instruct"),
]


def probe(kind, rid, base="https://huggingface.co", timeout=30):
    endpoint = "datasets" if kind == "dataset" else "models"
    url = f"{base}/api/{endpoint}/{rid}?blobs=true"
    req = urllib.request.Request(url, headers={"User-Agent": "geofactor-registry-probe/1.0"})
    rec = {"kind": kind, "requested_id": rid, "url": url}
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            rec["http_status"] = resp.status
            data = json.load(resp)
    except urllib.error.HTTPError as e:
        rec["http_status"] = e.code
        rec["error"] = f"HTTPError {e.code}"
        return rec
    except Exception as e:
        rec["http_status"] = None
        rec["error"] = f"{type(e).__name__}: {e}"
        return rec
    rec["canonical_id"] = data.get("id")
    rec["gated"] = data.get("gated")
    rec["private"] = data.get("private")
    rec["sha"] = data.get("sha")
    tags = data.get("tags") or []
    rec["license_tags"] = [t for t in tags if "license" in t]
    card = data.get("cardData") or {}
    rec["card_license"] = {k: card.get(k) for k in ("license", "license_name", "license_link")
                           if isinstance(card, dict) and k in card}
    sib = data.get("siblings") or []
    rec["n_files"] = len(sib)
    rec["total_bytes"] = sum(int(f.get("size") or 0) for f in sib if isinstance(f, dict))
    rec["total_gib"] = round(rec["total_bytes"] / (1024 ** 3), 3)
    rec["sample_files"] = [f.get("rfilename") for f in sib[:8] if isinstance(f, dict)]
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--ids", default="", help="override list as kind:id,kind:id")
    ap.add_argument("--base", default="https://huggingface.co")
    ap.add_argument("--timeout", type=int, default=30)
    args = ap.parse_args()
    ids = DEFAULT_IDS
    if args.ids:
        ids = [tuple(x.split(":", 1)) for x in args.ids.split(",")]
    out = {
        "probed_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "source": "Hugging Face Hub REST API /api/{datasets,models}/<id>?blobs=true (read-only)",
        "base": args.base,
        "note": "Registry probe only. No weights/data downloaded; no evaluation or training run.",
        "records": [probe(k, r, args.base, args.timeout) for k, r in ids],
    }
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf8")
    failed = [r["requested_id"] for r in out["records"] if r.get("http_status") != 200]
    print(json.dumps({"n": len(out["records"]), "ok": len(out["records"]) - len(failed),
                      "failed": failed, "out": str(path)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
