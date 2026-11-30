"""Keep the code shared with GeoFactorABC in sync.

GeoFactorABCD is a superset of the ABC core: the four modules below must stay byte-identical
so that a result produced in one repo can be reproduced in the other. D-specific files
(`geofactor/sketch/*`) and `docs/10..13` are never touched.

Usage:  python scripts/sync_shared.py --abc ../GeoFactorABC [--check]
"""
import argparse
import filecmp
import shutil
import sys
from pathlib import Path

SHARED = [
    "geofactor/geometry.py", "geofactor/problem.py", "geofactor/solve.py", "geofactor/evidence.py",
    "geofactor/feedback.py", "geofactor/evaluate.py", "geofactor/run.py", "geofactor/assemble.py",
    "geofactor/render.py", "geofactor/world.py", "geofactor/plan.py", "geofactor/perception.py",
    "geofactor/silhouette.py", "geofactor/associate.py", "geofactor/compile_factors.py",
    "geofactor/scene_builder.py", "geofactor/calibrate.py", "geofactor/reward.py", "geofactor/overlay.py",
    "geofactor/benchmark/eval.py", "geofactor/benchmark/baselines.py",
    "geofactor/providers/qwen.py", "geofactor/providers/plan_reader.py",
    "geofactor/providers/sam.py", "geofactor/providers/lines.py", "geofactor/providers/cloud.py",
    "geofactor/data/arkitscenes.py", "geofactor/data/cvbench.py", "geofactor/data/r3dbench.py",
    "geofactor/data/mindcube.py",
    "geofactor/checkpoint.py",
    "scripts/build_dataset.py", "scripts/run_benchmark.py", "scripts/run_qwen_evidence.py",
    "scripts/build_sft_data.py", "scripts/train_qwen_sft.py", "scripts/qwen_smoke.py",
    "scripts/run_cvbench_eval.py", "scripts/run_calibration.py", "scripts/run_multistart.py",
    "scripts/audit_r3d_gt.py", "scripts/run_mindcube_eval.py", "scripts/audit_arkit_gt.py",
    "scripts/run_arkit_qwen_baseline.py", "deploy/pack_arkit_for_eval.py",
    "scripts/build_arkit_scene.py", "scripts/run_arkit_abc.py", "scripts/vis_arkit_abc.py",
    "tests/test_reassoc.py", "tests/test_cvbench.py", "tests/test_checkpoint.py", "tests/test_r3dbench.py",
    "tests/test_mindcube.py", "tests/test_arkit_real.py", "tests/test_arkit_scene.py",
    "configs/p1_cover.json", "deploy/download_cvbench.sh", "deploy/build_cvbench_images.py", "deploy/run_cvbench_qwen.sh",
    "deploy/probe_hf_registry.py", "deploy/download_public_benchmarks.sh",
    "deploy/run_cvbench_full.sh", "deploy/scan_realestate.py", "deploy/select_research_scenes.py",
    "docs/BASELINE_REGISTRY.md", "docs/DATA_ACCESS_ACTIONS.md", "TASKS.md", "REVIEW/S4_real_data/INDEX.md",
]

# Whole directories shared byte-for-byte (each *.md file inside).
SHARED_DIRS = ["docs/papers"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--abc", default="../GeoFactorABC")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    src_root = Path(a.abc).resolve()
    here = Path(__file__).resolve().parents[1]
    drift = []
    for rel in SHARED:
        s, d = src_root / rel, here / rel
        if not s.exists():
            drift.append((rel, "missing in ABC"))
            continue
        if d.exists() and filecmp.cmp(s, d, shallow=False):
            continue
        drift.append((rel, "differs"))
        if not a.check:
            d.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(s, d)
    # Directory-level sync (papers, etc.): union of *.md files on both sides.
    for reldir in SHARED_DIRS:
        sd, dd = src_root / reldir, here / reldir
        if not sd.is_dir():
            continue
        for sf in sorted(sd.glob("*.md")):
            rel = f"{reldir}/{sf.name}"
            df = dd / sf.name
            if df.exists() and filecmp.cmp(sf, df, shallow=False):
                continue
            drift.append((rel, "differs"))
            if not a.check:
                df.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(sf, df)
    for rel, why in drift:
        print(f"{rel}: {why}" + ("" if a.check else " -> synced"))
    if a.check and drift:
        print(f"{len(drift)} file(s) out of sync", file=sys.stderr)
        return 1
    print("shared modules identical" if not drift else f"synced {len(drift)} file(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
