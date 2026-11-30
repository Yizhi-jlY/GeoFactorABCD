"""B-line model-in-the-loop run: Qwen labels candidate evidence, then B selects factors."""
import argparse, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from geofactor import problem, run as runner
from geofactor.providers.qwen import QwenVL, label_scene, MockVL


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-VL-4B-Instruct")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--limit", type=int, default=4)
    ap.add_argument("--config", default="configs/p0.json")
    ap.add_argument("--mock", action="store_true", help="contract test only, never reported")
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    ds = Path(a.dataset); manifest = json.loads((ds / "manifest.json").read_text())
    scenes = manifest["splits"]["test"][: a.limit]
    model = MockVL() if a.mock else QwenVL(a.model, revision=a.revision,
                                           log_path=Path(a.out) / "qwen_calls.jsonl")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows = []
    for s in scenes:
        d = Path(s["dir"]); raw = json.loads((d / "scene.json").read_text(encoding="utf8"))
        base = runner.run(problem.Problem(json.loads(json.dumps(raw))), cfg, "B")["metrics"]
        labeled = label_scene(model, json.loads(json.dumps(raw)), d)
        (out / f"labeled_{s['seed']}.json").write_text(json.dumps(labeled, indent=2))
        after = runner.run(problem.Problem(labeled), cfg, "B")["metrics"]
        rows.append({"scene": s["seed"], "mape_B": base["mape"], "mape_B_qwen": after["mape"],
                     "cov_B": base["coverage"], "cov_B_qwen": after["coverage"]})
        print(rows[-1])
    def mean(k): return float(np.mean([r[k] for r in rows if r[k] is not None])) if rows else None
    (out / "summary.json").write_text(json.dumps({"rows": rows,
        "mean_mape_B": mean("mape_B"), "mean_mape_B_qwen": mean("mape_B_qwen")}, indent=2))
    print("mean", mean("mape_B"), mean("mape_B_qwen"))


if __name__ == "__main__":
    main()
