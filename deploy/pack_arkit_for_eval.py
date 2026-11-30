"""Pack a minimal ARKitScenes eval bundle: per scene, 3 evenly-spaced RGB frames
+ the 3dod annotation JSON. Avoid copying hundreds of MB of unused frames to the GPU host.
Read-only w.r.t. source; writes a compact directory mirroring the expected layout:
  OUT/<video_id>/<video_id>/<video_id>_3dod_annotation.json
  OUT/<video_id>/<video_id>/<video_id>_frames/lowres_wide/<frame>.png
"""
import argparse
import shutil
from pathlib import Path


def pick_frames(wid, n):
    files = sorted(wid.glob("*.png"), key=lambda p: p.name)
    if len(files) <= n:
        return files
    idx = [round(i * (len(files) - 1) / (n - 1)) for i in range(n)] if n > 1 else [len(files) // 2]
    return [files[i] for i in sorted(set(idx))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", type=int, default=3)
    args = ap.parse_args()
    root, out = Path(args.root), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    anns = sorted(root.glob("*/*/*_3dod_annotation.json"))
    scenes = []
    for ann in anns:
        sid = ann.name.split("_")[0]
        dst_base = out / sid / sid
        frames_dir = dst_base / f"{sid}_frames"
        (frames_dir / "lowres_wide").mkdir(parents=True, exist_ok=True)
        shutil.copy2(ann, dst_base / ann.name)
        src_wide = root / sid / sid / f"{sid}_frames" / "lowres_wide"
        for f in pick_frames(src_wide, args.frames):
            shutil.copy2(f, frames_dir / "lowres_wide" / f.name)
        scenes.append(sid)
    manifest = out / "manifest.json"
    import json
    manifest.write_text(json.dumps({"scenes": scenes, "n": len(scenes),
                                    "frames_per_scene": args.frames}, indent=2), encoding="utf8")
    print(f"packed {len(scenes)} scenes -> {out}")


if __name__ == "__main__":
    main()
