"""Calibrate a Qwen size-prior scale bias on the authorized Office235 dev split."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any


def _sha256(path:Path)->str:
    h=hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b""):h.update(block)
    return h.hexdigest()


def build_qwen_prior_scale_calibration(qwen_candidate_root:Path,development_scale_fit_root:Path,
                                       out:Path)->dict[str,Any]:
    qwen_candidate_root=qwen_candidate_root.resolve();development_scale_fit_root=development_scale_fit_root.resolve()
    out=out.resolve()
    if out.exists():raise FileExistsError(f"refusing to overwrite Qwen prior calibration: {out}")
    qroute=json.loads((qwen_candidate_root/"scale_route.json").read_text(encoding="utf-8"))
    qfreeze_path=qwen_candidate_root/"V3_2_QWEN_PRIOR_METRIC_CANDIDATE_FROZEN.json"
    qside=qwen_candidate_root/"V3_2_QWEN_PRIOR_METRIC_CANDIDATE_FROZEN.sha256"
    if not qfreeze_path.is_file() or not qside.is_file():
        qfreeze_path=qwen_candidate_root/"V3_1_QWEN_PRIOR_METRIC_CANDIDATE_FROZEN.json"
        qside=qwen_candidate_root/"V3_1_QWEN_PRIOR_METRIC_CANDIDATE_FROZEN.sha256"
    if not qfreeze_path.is_file() or not qside.is_file() or _sha256(qfreeze_path)!=qside.read_text(encoding="ascii").split()[0]:
        raise RuntimeError("Qwen prior metric candidate freeze is invalid")
    qfreeze=json.loads(qfreeze_path.read_text(encoding="utf-8"))
    for row in qfreeze.get("files",[]):
        p=qwen_candidate_root/row["path"]
        if not p.is_file() or p.stat().st_size!=row.get("bytes") or _sha256(p)!=row.get("sha256"):
            raise RuntimeError(f"frozen Qwen scale candidate artifact changed: {row.get('path')}")
    dev_path=development_scale_fit_root/"office235_geometry_development_scale_fit.json"
    dev=json.loads(dev_path.read_text(encoding="utf-8"))
    if dev.get("data_split")!="Office235_development_only; user-authorized" or dev.get("independent_test_set_used") is not False:
        raise RuntimeError("scale correction must be fitted and marked on Office235 development data")
    geometry_sha=qroute.get("geometry_freeze_sha256")
    if dev.get("prediction_freeze_sha256")!=geometry_sha:
        raise RuntimeError("Qwen prior scale and minimax development fit must share a frozen geometry input")
    raw_scale=float(qroute["scale_m_per_vggt_unit"])
    target_scale=float(dev["development_minimax_fitted_scale_m_per_vggt_unit"])
    if raw_scale<=0 or target_scale<=0:raise ValueError("source scales must be positive")
    correction=target_scale/raw_scale
    if not math.isfinite(correction):raise ValueError("invalid Qwen scale correction")
    doc={"schema_version":"1.0","protocol":"GeoFactor_V3.2_Qwen_prior_global_scale_calibration",
        "status":"frozen_development_calibration_factor",
        "calibration_split":"Office235_development","independent_test_used":False,
        "geometry_freeze_sha256":geometry_sha,
        "qwen_prior_candidate_freeze_sha256":_sha256(qfreeze_path),
        "qwen_prior_library_freeze_sha256":qroute.get("qwen_prior_freeze_sha256"),
        "development_scale_ablation_sha256":_sha256(dev_path),
        "uncorrected_qwen_prior_scale_m_per_vggt_unit":raw_scale,
        "development_target_scale_m_per_vggt_unit":target_scale,
        "scale_correction_factor":correction,
        "objective":"minimize maximum per-object MAPE across uniquely mapped Office235 development objects",
        "room_dimensions_used_for_scale_correction":False,
        "office235_development_labels_used_for_calibration":True,
        "ground_truth_used_for_inference":False,
        "interpretation":"A frozen multiplicative correction to Qwen's image/category-prior scale. This is a dev-trained calibration, not an independent accuracy result."}
    out.mkdir(parents=True,exist_ok=False)
    path=out/"qwen_prior_scale_calibration.json"
    path.write_text(json.dumps(doc,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    freeze={"freeze_schema":"GeoFactor V3.2 Qwen scale calibration v1","status":"FROZEN_QWEN_PRIOR_CALIBRATION",
        "ground_truth_used_for_inference":False,"independent_test_used":False,
        "files":[{"path":path.name,"bytes":path.stat().st_size,"sha256":_sha256(path)}]}
    fpath=out/"QWEN_PRIOR_SCALE_CALIBRATION_FROZEN.json"
    fpath.write_text(json.dumps(freeze,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    (out/"QWEN_PRIOR_SCALE_CALIBRATION_FROZEN.sha256").write_text(
        f"{_sha256(fpath)}  {fpath.name}\n",encoding="ascii")
    return doc


def main()->int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qwen-candidate-root",type=Path,required=True)
    parser.add_argument("--development-scale-fit-root",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    print(json.dumps(build_qwen_prior_scale_calibration(args.qwen_candidate_root,
        args.development_scale_fit_root,args.out),ensure_ascii=False,indent=2))
    return 0


if __name__=="__main__":raise SystemExit(main())
