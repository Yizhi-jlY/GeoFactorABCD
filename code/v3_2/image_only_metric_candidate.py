"""Align MapAnything metric camera groups to a frozen V3.2 room gauge."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from mapanything_metric_scale import _build_metric_predictions, _fit_similarity, _sha256, _verify_v3_freeze


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _verify_mapanything(root: Path) -> tuple[dict[str, Any], str]:
    freeze_path = root/"V3_2_MAPANYTHING_CANDIDATE_FROZEN.json"
    side = root/"V3_2_MAPANYTHING_CANDIDATE_FROZEN.sha256"
    if not freeze_path.is_file() or not side.is_file():
        freeze_path = root/"V3_1_MAPANYTHING_CANDIDATE_FROZEN.json"
        side = root/"V3_1_MAPANYTHING_CANDIDATE_FROZEN.sha256"
    if not freeze_path.is_file() or not side.is_file():raise RuntimeError("MapAnything freeze is missing")
    digest=_sha256(freeze_path)
    if side.read_text(encoding="ascii").split()[0]!=digest:raise RuntimeError("MapAnything freeze SHA mismatch")
    freeze=_read_json(freeze_path)
    for row in freeze.get("files",[]):
        file=root/row["path"]
        if not file.is_file() or file.stat().st_size!=row.get("bytes") or _sha256(file)!=row.get("sha256"):
            raise RuntimeError(f"frozen MapAnything artifact changed: {row.get('path')}")
    summary=_read_json(root/"mapanything_run_summary.json")
    if summary.get("ground_truth_used") is not False or summary.get("room_dimensions_used"):
        raise RuntimeError("image-only scale route must not use labels or room dimensions")
    return freeze,digest


def run_image_only_metric_candidate(geometry_root:Path,mapanything_root:Path,out:Path,
                                   minimum_group_camera_count:int=3)->dict[str,Any]:
    geometry_root,mapanything_root,out=geometry_root.resolve(),mapanything_root.resolve(),out.resolve()
    if out.exists():raise FileExistsError(f"refusing to overwrite image-only scale candidate: {out}")
    geometry_freeze,geometry_sha=_verify_v3_freeze(geometry_root)
    mapany_freeze,mapany_sha=_verify_mapanything(mapanything_root)
    geometry_doc=_read_json(geometry_root/"predictions_metric.json")
    geometry_cameras=_read_json(geometry_root/"camera_poses_vggt_slam_aligned.json")
    mapany_cameras=_read_json(mapanything_root/"camera_poses_mapanything_metric.json")
    geometry_rows={str(row["observation_id"]):row for row in geometry_cameras.get("poses",[])}
    grouped:dict[str,list[tuple[str,np.ndarray,np.ndarray]]]={}
    for row in mapany_cameras.get("poses",[]):
        view_id=str(row.get("observation_id",""));group=str(row.get("aspect_group",""))
        source=row.get("camera_to_world_mapanything_metric")
        target=geometry_rows.get(view_id,{}).get("camera_to_world_room")
        if not view_id or not group or source is None or target is None:continue
        source=np.asarray(source,dtype=np.float64);target=np.asarray(target,dtype=np.float64)
        if source.shape!=(4,4) or target.shape!=(4,4):continue
        grouped.setdefault(group,[]).append((view_id,target[:3,3],source[:3,3]))
    group_fits={};residual_rows=[];valid_scales=[]
    for group,rows in sorted(grouped.items()):
        if len(rows)<minimum_group_camera_count:
            group_fits[group]={"status":"insufficient_camera_pairs","camera_pair_count":len(rows),
                "scale_m_per_vggt_unit":None}
            continue
        v3=np.stack([row[1] for row in rows]);metric=np.stack([row[2] for row in rows])
        fit=_fit_similarity(v3,metric)
        scale=float(fit["scale_dst_units_per_src_unit"])
        if not math.isfinite(scale) or scale<=0:continue
        valid_scales.append(scale)
        group_fits[group]={"status":"image_only_camera_trajectory_scale_candidate",
            "camera_pair_count":len(rows),"inlier_camera_count":fit["inlier_camera_count"],
            "scale_m_per_vggt_unit":scale,
            "camera_center_residual_median_m":fit["camera_center_residual_median_dst_units"],
            "camera_center_residual_p95_m":fit["camera_center_residual_p95_dst_units"],
            "not_a_confidence_score":True}
        for i,(view_id,_,_) in enumerate(rows):
            residual_rows.append({"observation_id":view_id,"aspect_group":group,
                "alignment_inlier":bool(fit["inlier_mask"][i]),
                "camera_center_residual_m":float(fit["camera_center_residuals_dst_units"][i]),
                "scale_m_per_vggt_unit":scale})
    if not valid_scales:raise RuntimeError("no MapAnything aspect group had enough camera pairs for metric alignment")
    scale=float(np.exp(np.median(np.log(valid_scales))))
    spread=max(valid_scales)/min(valid_scales)-1 if len(valid_scales)>1 else 0.0
    route={"route":"MapAnything_image_only_metric_camera_trajectory_realigned_to_current_V3_geometry",
        "status":"approximate_image_only_metric_scale_estimate",
        "scale_m_per_vggt_unit":scale,"units":"metres per V3.2 VGGT unit",
        "room_dimensions_input":None,"floorplan_input":None,"office_measurements_input":None,
        "sealed_ground_truth_input":None,"ground_truth_used":False,
        "base_geometry_prediction_freeze_sha256":geometry_sha,
        "mapanything_candidate_freeze_sha256":mapany_sha,
        "aspect_group_camera_trajectory_fits":group_fits,
        "aspect_group_scale_max_min_spread":spread,
        "fusion":"equal_weight_geometric_median_of_valid_aspect_group_scales",
        "not_a_confidence_score":True,
        "warning":"MapAnything reconstruction is image-only; grouped pose residuals and scale spread are diagnostic, not confidence values"}
    candidate=_build_metric_predictions(geometry_doc,scale,route)
    candidate["protocol_id"]="GeoFactor_OfficeBlind_V3.2_MapAnything_image_only_metric_scale"
    candidate["scale_source"]="MapAnything_image_only_metric_geometry"
    candidate["ground_truth_used"]=False;candidate["room_dimensions_used"]=False;candidate["floorplan_used"]=False
    for obj in candidate.get("objects",[]):obj["scale_source"]="MapAnything_image_only_metric_geometry"
    out.mkdir(parents=True,exist_ok=False)
    (out/"predictions_metric.json").write_text(json.dumps(candidate,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    (out/"scale_route.json").write_text(json.dumps(route,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    segments=[segment for obj in candidate.get("objects",[]) for segment in obj.get("axis_segments_metric",[])]
    (out/"object_metric_dimensions.json").write_text(json.dumps({"scale_m_per_vggt_unit":scale,
        "objects":candidate.get("objects",[]),"ground_truth_used":False},ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    (out/"object_axis_segments_metric.json").write_text(json.dumps({"objects":segments,
        "ground_truth_used":False},ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    with (out/"camera_alignment_by_group.csv").open("w",encoding="utf-8-sig",newline="") as stream:
        fields=["observation_id","aspect_group","alignment_inlier","camera_center_residual_m","scale_m_per_vggt_unit"]
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(residual_rows)
    files=sorted(path for path in out.iterdir() if path.is_file())
    freeze={"freeze_schema":"GeoFactor OfficeBlind V3.2 image-only metric scale candidate v1",
        "status":"FROZEN_IMAGE_ONLY_METRIC_CANDIDATE","base_geometry_prediction_freeze_sha256":geometry_sha,
        "mapanything_candidate_freeze_sha256":mapany_sha,"ground_truth_used":False,
        "room_dimensions_used":False,"floorplan_used":False,
        "files":[{"path":path.name,"bytes":path.stat().st_size,"sha256":_sha256(path)} for path in files]}
    freeze_path=out/"V3_2_IMAGE_ONLY_METRIC_CANDIDATE_FROZEN.json"
    freeze_path.write_text(json.dumps(freeze,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    digest=_sha256(freeze_path)
    (out/"V3_2_IMAGE_ONLY_METRIC_CANDIDATE_FROZEN.sha256").write_text(f"{digest}  {freeze_path.name}\n",encoding="ascii")
    return {"status":freeze["status"],"out":str(out),"scale_m_per_vggt_unit":scale,
        "aspect_group_scales":{group:info.get("scale_m_per_vggt_unit") for group,info in group_fits.items()},
        "aspect_group_scale_max_min_spread":spread,"image_only_candidate_freeze_sha256":digest,
        "ground_truth_used":False,"room_dimensions_used":False,"floorplan_used":False}


def main()->int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry-root",type=Path,required=True)
    parser.add_argument("--mapanything-root",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--minimum-group-camera-count",type=int,default=3)
    args=parser.parse_args()
    print(json.dumps(run_image_only_metric_candidate(args.geometry_root,args.mapanything_root,args.out,
        args.minimum_group_camera_count),ensure_ascii=False,indent=2))
    return 0


if __name__=="__main__":raise SystemExit(main())
