"""P0 RGB/model-input shape, dtype, range and transform audit; no model weights loaded."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

from geometry_core import pad_transform, transform_record


def inspect(root:Path,image_list:Path,out:Path)->dict:
    rows=list(csv.DictReader(image_list.open(encoding="utf-8-sig",newline="")))
    if not rows:raise RuntimeError("empty inference image list")
    image_records=[];paths=[]
    for r in rows:
        p=root/"blind_input"/r["normalized_path"]
        with Image.open(p) as im:
            arr=np.asarray(im.convert("RGB"))
        if arr.dtype!=np.uint8 or arr.ndim!=3 or arr.shape[2]!=3:
            raise RuntimeError(f"unexpected RGB contract for {r['observation_id']}: {arr.shape}/{arr.dtype}")
        tr=pad_transform(arr.shape[1],arr.shape[0])
        image_records.append({"observation_id":r["observation_id"],"path":r["normalized_path"],
                              "shape":list(arr.shape),"dtype":str(arr.dtype),"range":[int(arr.min()),int(arr.max())],
                              "mean_rgb":[float(x) for x in arr.mean((0,1))],
                              "pad_transform":transform_record(tr)})
        paths.append(str(p))
    import torch
    from vggt.utils.load_fn import load_and_preprocess_images
    batch=load_and_preprocess_images(paths,mode="pad")
    net=batch.detach().cpu().numpy()
    if net.shape!=(len(rows),3,518,518):
        raise RuntimeError(f"VGGT input contract mismatch: {net.shape}")
    result={"status":"PASS","n_views":len(rows),"source_kinds":{
                k:sum(x["source_kind"]==k for x in rows) for k in sorted({x["source_kind"] for x in rows})},
            "original_rgb":{"shape_semantics":"H,W,RGB","dtype":"uint8","range_per_image":True},
            "vggt_input":{"shape":list(net.shape),"dtype":str(batch.dtype),
                          "range":[float(net.min()),float(net.max())],
                          "preprocess":"official VGGT load_and_preprocess_images(mode=pad)",
                          "all_views_518_square":True},
            "images":image_records,"ground_truth_accessed":False}
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    return result


def main()->int:
    ap=argparse.ArgumentParser();ap.add_argument("--root",type=Path,required=True)
    ap.add_argument("--image-list",type=Path,required=True);ap.add_argument("--out",type=Path,required=True)
    a=ap.parse_args();r=inspect(a.root,a.image_list,a.out)
    print(json.dumps({"status":r["status"],"n_views":r["n_views"],"vggt_input":r["vggt_input"]["shape"]}))
    return 0

if __name__=="__main__":raise SystemExit(main())
