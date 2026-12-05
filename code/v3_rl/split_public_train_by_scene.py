"""Make a scene-disjoint train/validation split from public ARKit train rows."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def split_public_train(source: Path, out: Path, validation_scene_ids: list[str]) -> dict[str, Any]:
    source=source.resolve();out=out.resolve()
    if out.exists():
        raise FileExistsError(f"refusing to overwrite public-train split: {out}")
    source_manifest_path=source/"TRAIN_DATA_MANIFEST.json"
    source_jsonl=source/"train.jsonl"
    image_root=source/"images"
    if not source_manifest_path.is_file() or not source_jsonl.is_file() or not image_root.is_dir():
        raise FileNotFoundError("source public-train bundle requires manifest, train.jsonl, and images/")
    source_manifest=json.loads(source_manifest_path.read_text(encoding="utf-8"))
    if source_manifest.get("source_dataset")!="arkit10_qwen" or source_manifest.get("source_split")!="train_only":
        raise ValueError("only the declared public ARKit train split can be divided")
    if any(source_manifest.get(key) is True for key in
           ("val_test_scenes_loaded","office235_photos_loaded","sealed_evaluator_loaded")):
        raise ValueError("source training manifest declares forbidden validation, Office, or evaluator data")
    rows=[json.loads(line) for line in source_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows or any(row.get("split")!="train" for row in rows):
        raise ValueError("source JSONL must contain public train rows only")
    available={str(row.get("scene_id")) for row in rows}
    holdout={str(x) for x in validation_scene_ids}
    if not holdout or not holdout.issubset(available):
        raise ValueError(f"validation scenes must be a nonempty subset of source train scenes; found {sorted(holdout-available)}")
    train_rows=[row for row in rows if str(row.get("scene_id")) not in holdout]
    val_rows=[row for row in rows if str(row.get("scene_id")) in holdout]
    if not train_rows or not val_rows:
        raise ValueError("scene split produced an empty train or validation partition")
    train_ids=sorted({str(row["scene_id"]) for row in train_rows})
    val_ids=sorted({str(row["scene_id"]) for row in val_rows})
    out.mkdir(parents=True,exist_ok=False)
    (out/"images").symlink_to(image_root,target_is_directory=True)
    train_path=out/"train.jsonl";val_path=out/"validation.jsonl"
    train_path.write_text("".join(json.dumps(row,ensure_ascii=False)+"\n" for row in train_rows),encoding="utf-8")
    val_path.write_text("".join(json.dumps(row,ensure_ascii=False)+"\n" for row in val_rows),encoding="utf-8")
    scene_rows={str(row["scene_id"]):row for row in source_manifest.get("scene_sha256",[])
                if isinstance(row,dict) and row.get("scene_id") is not None}
    if not set(train_ids+val_ids).issubset(scene_rows):
        raise ValueError("some JSONL scene IDs are absent from the source manifest")
    train_manifest={**source_manifest,"status":"PUBLIC_TRAIN_SCENE_DISJOINT_SPLIT_READY",
        "scene_sha256":[scene_rows[x] for x in train_ids],"train_scene_ids":train_ids,
        "train_scene_count":len(train_ids),"train_sample_count":len(train_rows),
        "source_jsonl_sha256":_sha256(source_jsonl),"source_manifest_sha256":_sha256(source_manifest_path),
        "validation_scene_ids":val_ids,"validation_rows_written_separately":True,
        "validation_source":"public ARKit train split; held out by scene before RL",
        "val_test_scenes_loaded":False,"office235_photos_loaded":False,
        "sealed_evaluator_loaded":False,"office_furniture_measurements_loaded":False}
    train_image_names={Path(str(image)).name for row in train_rows for image in row.get("images",[])}
    source_image_hashes=source_manifest.get("input_rgb_sha256",[])
    if isinstance(source_image_hashes,list):
        train_manifest["input_rgb_sha256"]=[item for item in source_image_hashes
            if isinstance(item,dict) and str(item.get("overlay","")) in train_image_names]
    train_manifest["relation_view_row_count"]=sum(row.get("task_type")=="scene_relation" for row in train_rows)
    train_manifest["furniture_prior_scale_sample_count"]=sum(
        row.get("task_type")=="furniture_prior_scale_selection" for row in train_rows)
    train_manifest["room_anchor_synthetic_sample_count"]=sum(
        row.get("task_type")=="room_anchor_axis_association" for row in train_rows)
    train_manifest["synthetic_detection_dropout_count"]=sum(
        row.get("task_type")=="synthetic_detection_dropout" for row in train_rows)
    (out/"TRAIN_DATA_MANIFEST.json").write_text(
        json.dumps(train_manifest,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    split_manifest={"schema_version":"1.0","status":"PUBLIC_TRAIN_SCENE_DISJOINT_SPLIT_READY",
        "source_train_jsonl_sha256":_sha256(source_jsonl),
        "source_train_manifest_sha256":_sha256(source_manifest_path),
        "train_scene_ids":train_ids,"validation_scene_ids":val_ids,
        "train_row_count":len(train_rows),"validation_row_count":len(val_rows),
        "train_jsonl_sha256":_sha256(train_path),"validation_jsonl_sha256":_sha256(val_path),
        "validation_data_is_public_training_split":True,"office235_or_sealed_data_used":False}
    (out/"SPLIT_MANIFEST.json").write_text(
        json.dumps(split_manifest,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    return split_manifest


def main()->int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--validation-scene-ids",nargs="+",required=True)
    args=parser.parse_args()
    print(json.dumps(split_public_train(args.source,args.out,args.validation_scene_ids),
        ensure_ascii=False,indent=2))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
