"""VGGT worker with chunked joint views, pad transforms and saved world points.

VGGT extrinsics are saved as world-to-camera [R|t] in OpenCV camera axes. Its input
uses the official 518px pad preprocessing so portrait views are not vertically cropped.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

VGGT_CODE = Path.home() / "local/geofactor/baselines/vggt"
MODEL = Path.home() / "local/geofactor/models/components/VGGT-1B"
sys.path.insert(0, str(VGGT_CODE))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from geometry_core import pad_transform, reprojection_audit, transform_record  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--blind-root", type=Path, required=True)
    ap.add_argument("--image-list", type=Path, required=True)
    ap.add_argument("--observations", nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--size", type=int, default=518)
    args = ap.parse_args()
    if len(args.observations) > 8:
        raise SystemExit("VGGT forward chunks are capped at 8 views")
    if any("ground_truth" in p.name.lower() or "sealed" in p.name.lower()
           for p in args.blind_root.rglob("*")):
        raise SystemExit("sealed GT marker found under inference root")
    rows = list(csv.DictReader(args.image_list.open(encoding="utf-8-sig", newline="")))
    by_id = {r["observation_id"]: r for r in rows}
    unknown = [x for x in args.observations if x not in by_id]
    if unknown:
        raise SystemExit(f"unknown observation ids: {unknown}")
    paths = [args.blind_root / by_id[x]["normalized_path"] for x in args.observations]
    if any(not p.is_file() for p in paths):
        raise SystemExit("one or more normalized blind images are missing")
    args.out.mkdir(parents=True, exist_ok=True)

    import torch
    from PIL import Image
    from vggt.models.vggt import VGGT
    from vggt.utils.load_fn import load_and_preprocess_images
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    model = VGGT.from_pretrained(str(MODEL)).to("cuda").eval()
    imgs = load_and_preprocess_images([str(p) for p in paths], mode="pad").to("cuda")
    if list(imgs.shape[-2:]) != [args.size, args.size]:
        raise SystemExit(f"unexpected VGGT input shape {list(imgs.shape)}")
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        pred = model(imgs)
    ext, intr = pose_encoding_to_extri_intri(
        pred["pose_enc"], image_size_hw=(args.size, args.size))
    ext = ext[0].float().cpu().numpy()
    intr = intr[0].float().cpu().numpy()
    depth = pred["depth"][0, ..., 0].float().cpu().numpy()
    depth_conf = pred["depth_conf"][0].float().cpu().numpy()
    world_points = pred["world_points"][0].float().cpu().numpy()
    world_conf = pred["world_points_conf"][0].float().cpu().numpy()
    rgb_net = (imgs.detach().float().clamp(0, 1).cpu().numpy().transpose(0, 2, 3, 1) * 255.0 + 0.5).astype(np.uint8)
    transforms, reprojections = [], []
    for i, obs in enumerate(args.observations):
        with Image.open(paths[i]) as im:
            w, h = im.size
        tr = pad_transform(w, h, args.size)
        transforms.append(transform_record(tr))
        content = np.zeros((args.size, args.size), dtype=bool)
        content[tr.pad_top:tr.pad_top + tr.resized_height,
                tr.pad_left:tr.pad_left + tr.resized_width] = True
        reprojections.append(reprojection_audit(world_points[i], ext[i], intr[i], content))
    np.savez_compressed(args.out / "geometry_chunk.npz",
                        ext=ext.astype(np.float32), intr=intr.astype(np.float32),
                        depth=depth.astype(np.float16), depth_conf=depth_conf.astype(np.float16),
                        world_points=world_points.astype(np.float16),
                        conf=world_conf.astype(np.float16), rgb_net=rgb_net,
                        observation_ids=np.asarray(args.observations),
                        transforms=np.asarray([t["affine_original_to_network"] for t in transforms],
                                              dtype=np.float32),
                        original_sizes=np.asarray([[t["original_width"], t["original_height"]]
                                                   for t in transforms], dtype=np.int32))
    metadata = {"observation_ids": args.observations,
                "preprocessing": "official VGGT load_and_preprocess_images(mode='pad')",
                "input_shape": list(imgs.shape), "ext_convention": "world_to_camera [R|t]",
                "camera_axes": "OpenCV x-right,y-down,z-forward",
                "intrinsics_pixel_domain": "518x518 padded network input pixels",
                "transforms": transforms, "self_reprojection_audit": reprojections,
                "geometry_keys": ["intr", "ext", "depth", "depth_conf", "world_points", "conf", "rgb_net"],
                "n_world_points": int(world_points.shape[0] * world_points.shape[1] * world_points.shape[2]),
                "scale_status": "vggt_arbitrary_units; metric fit is a separate downstream protocol"}
    (args.out / "chunk_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2),
                                                   encoding="utf-8")
    print(f"views={len(args.observations)} input={list(imgs.shape)} points={metadata['n_world_points']}",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
