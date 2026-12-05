"""Run relation extraction, optional local Qwen review, and physics optimization.

All outputs are isolated in a new directory under a previously frozen V2.5 run.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

from scene_relations import generate as generate_relations

CODE=Path(__file__).resolve().parent


def _sha256(path:Path)->str:
    h=hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b""):h.update(block)
    return h.hexdigest()


def _run(command:list[str],log_path:Path)->int:
    log_path.parent.mkdir(parents=True,exist_ok=True)
    with log_path.open("w",encoding="utf-8") as stream:
        result=subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT,text=True)
    return int(result.returncode)


def main()->int:
    ap=argparse.ArgumentParser(description="V2.5 scene relations + Qwen evidence + physical optimizer")
    ap.add_argument("--run-root",type=Path,required=True)
    ap.add_argument("--project-root",type=Path,required=True)
    ap.add_argument("--relation-config",type=Path,required=True)
    ap.add_argument("--physics-config",type=Path,default=CODE.parent/"config"/"scene_physics_optimizer.json")
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--run-qwen",action="store_true",help="run the local Qwen-VL relation/recall audit")
    ap.add_argument("--qwen-model",type=Path,default=None)
    ap.add_argument("--qwen-adapter",type=Path,default=None)
    ap.add_argument("--qwen-min-free-mib",type=int,default=24576)
    ap.add_argument("--qwen-wait-hours",type=float,default=0.0)
    ap.add_argument("--qwen-limit",type=int,default=0)
    ap.add_argument("--scale-evidence-request",type=Path,default=None,
                    help="optional Qwen scale-evidence selection request; numeric scale remains solver-computed")
    ap.add_argument("--scale-evidence-out",type=Path,default=None)
    ap.add_argument("--floorplan-image",type=Path,default=None,
                    help="optional floorplan image for direct Qwen-VL dimension/axis reading")
    ap.add_argument("--run-object-recall",action="store_true",
                    help="send high-confidence missed 2D proposals through SAM3 and cached VGGT association")
    ap.add_argument("--recall-assets-root",type=Path,default=None,
                    help="base inference run directory containing model_outputs/qwen, sam3 and reconstruction_retry")
    ap.add_argument("--recall-scale-estimate",type=Path,default=None)
    ap.add_argument("--sam-python",type=Path,default=None)
    ap.add_argument("--association-python",type=Path,default=None)
    ap.add_argument("--recall-min-confidence",type=float,default=0.75)
    ap.add_argument("--sam-min-free-mib",type=int,default=12288)
    ap.add_argument("--sam-wait-hours",type=float,default=0.0)
    ap.add_argument("--run-metric-scale",action="store_true",
                    help="after physics, apply a room-anchor route or Qwen-selected public furniture priors")
    ap.add_argument("--metric-room-anchor-config",type=Path,default=None)
    ap.add_argument("--metric-room-scale-route",type=Path,default=None)
    ap.add_argument("--metric-v21-root",type=Path,default=None,
                    help="frozen V2.1 geometry root; defaults to --run-root for a fresh plan-anchor solve")
    ap.add_argument("--metric-room-wall-config",type=Path,default=None)
    ap.add_argument("--metric-room-length-config",type=Path,default=None)
    ap.add_argument("--metric-v22-source",type=Path,default=None)
    ap.add_argument("--metric-furniture-priors",type=Path,default=None)
    ap.add_argument("--metric-bootstrap",type=int,default=1000)
    args=ap.parse_args()
    run_root=args.run_root.resolve();project_root=args.project_root.resolve();out=args.out.resolve()
    metric_furniture_priors=args.metric_furniture_priors.resolve() if args.metric_furniture_priors is not None else None
    if out.exists():raise FileExistsError(f"refusing to overwrite interaction pipeline output: {out}")
    if not args.relation_config.is_file():raise FileNotFoundError(args.relation_config)
    if not args.physics_config.is_file():raise FileNotFoundError(args.physics_config)
    if args.run_object_recall and not args.run_qwen:
        raise ValueError("--run-object-recall requires --run-qwen to produce a frozen Qwen detection audit")
    if args.scale_evidence_request is not None and not args.run_qwen:
        raise ValueError("--scale-evidence-request requires --run-qwen")
    if args.floorplan_image is not None and not args.run_qwen:
        raise ValueError("--floorplan-image requires --run-qwen")
    if args.run_metric_scale and metric_furniture_priors is not None and not args.run_qwen and args.scale_evidence_request is None and args.scale_evidence_out is None:
        raise ValueError("furniture-prior scale selection requires Qwen evidence selection")
    if args.run_metric_scale and args.metric_room_anchor_config is None and metric_furniture_priors is None and args.scale_evidence_request is None and args.scale_evidence_out is None and args.floorplan_image is None and not args.run_qwen:
        raise ValueError("--run-metric-scale requires room anchors, Qwen evidence, or public furniture priors")
    out.mkdir(parents=True,exist_ok=False)
    relation_dir=out/"relation_evidence"
    relation_summary=generate_relations(run_root,args.relation_config,project_root,relation_dir)
    request=relation_dir/"scene_relation_reasoner_request.json"
    relation_response=relation_dir/"qwen_scene_relations.json"
    scale_request=args.scale_evidence_request.resolve() if args.scale_evidence_request is not None else None
    scale_request_build_status="not_requested"
    if scale_request is None and args.run_metric_scale and args.run_qwen:
        scale_request=relation_dir/"scale_evidence_request_v3.json"
        builder=CODE/"v3_rl"/"build_scale_evidence_request.py"
        build_command=[sys.executable,str(builder),
            "--predictions",str(relation_dir/"predictions_v2_5_interaction_candidate.json"),
            "--out",str(scale_request)]
        if metric_furniture_priors is not None:
            build_command.extend(["--furniture-priors",str(metric_furniture_priors)])
        if args.metric_room_anchor_config is not None:
            build_command.extend(["--room-anchor-config",str(args.metric_room_anchor_config.resolve())])
        if args.floorplan_image is not None:
            build_command.extend(["--floorplan-image",str(args.floorplan_image.resolve())])
        build_log=relation_dir/"scale_evidence_request_builder.log"
        build_exit=_run(build_command,build_log)
        scale_request_build_status="done" if build_exit==0 else f"failed_exit_{build_exit}"
        if build_exit!=0:raise RuntimeError(f"V3 scale-evidence request builder failed; see {build_log}")
    scale_evidence_out=(args.scale_evidence_out.resolve() if args.scale_evidence_out is not None
                        else relation_dir/"qwen_scale_evidence.json")
    qwen_status="not_run"
    qwen_log=relation_dir/"qwen_worker.log"
    if args.run_qwen:
        worker=CODE/"model_workers"/"scene_relation_qwen_worker.py"
        command=[sys.executable,str(worker),"--request",str(request),
            "--associations",str(run_root/"instance_associations.json"),
            "--image-list",str(project_root/"inference_image_list.csv"),
            "--blind-root",str(project_root/"blind_input"),"--out",str(relation_response),
            "--log",str(relation_dir/"qwen_generation.jsonl"),"--min-free-mib",str(args.qwen_min_free_mib),
            "--wait-for-gpu-seconds",str(int(max(0.0,args.qwen_wait_hours)*3600)),
            "--limit",str(args.qwen_limit)]
        if args.qwen_model is not None:command.extend(["--model",str(args.qwen_model)])
        if args.qwen_adapter is not None:command.extend(["--adapter",str(args.qwen_adapter)])
        if scale_request is not None:
            command.extend(["--scale-evidence-request",str(scale_request),
                            "--scale-evidence-out",str(scale_evidence_out)])
        code=_run(command,qwen_log)
        qwen_status="done" if code==0 else f"failed_exit_{code}"
    metric_evidence_input=scale_evidence_out
    visibility_enrichment_status="not_requested"
    if args.run_metric_scale and qwen_status=="done" and scale_request is not None and scale_evidence_out.is_file():
        enriched_evidence=relation_dir/"qwen_scale_evidence_metric_input.json"
        enrich_command=[sys.executable,str(CODE/"v3_rl"/"enrich_scale_evidence_visibility.py"),
            "--qwen-scale-evidence",str(scale_evidence_out),
            "--qwen-relations",str(relation_response),
            "--scale-request",str(scale_request),"--out",str(enriched_evidence)]
        enrich_log=relation_dir/"scale_evidence_visibility_enrichment.log"
        enrich_exit=_run(enrich_command,enrich_log)
        visibility_enrichment_status="done" if enrich_exit==0 else f"failed_exit_{enrich_exit}"
        if enrich_exit==0:metric_evidence_input=enriched_evidence
    room_frame=run_root/"room_frame.json"
    if not room_frame.is_file():room_frame=project_root/"room_frame.json"
    if not room_frame.is_file():room_frame=project_root/"geometry_room_frame.json"
    camera_poses=run_root/"camera_poses.json"
    if not camera_poses.is_file():camera_poses=project_root/"camera_poses.json"
    physics_dir=out/"physics_candidate"
    command=[sys.executable,str(CODE/"scene_physics_optimizer.py"),
        "--request",str(request),"--base-prediction",str(relation_dir/"predictions_v2_5_interaction_candidate.json"),
        "--base-freeze",str(run_root/"FINAL_PREDICTIONS_FROZEN.json"),
        "--relation-candidate-freeze",str(relation_dir/"INTERACTION_CANDIDATES_FROZEN.json"),
        "--scene-relations",str(relation_dir/"scene_relations.json"),
        "--relation-config",str(args.relation_config),"--room-frame",str(room_frame),
        "--camera-poses",str(camera_poses),
        "--scale-route",str(run_root/"scale_route.json"),"--physics-config",str(args.physics_config),
        "--project-root",str(project_root),"--out",str(physics_dir)]
    if qwen_status=="done":
        command.extend(["--qwen-response",str(relation_response),
                        "--qwen-freeze",str(relation_response.with_suffix(relation_response.suffix+".freeze.json"))])
    physics_log=out/"physics_optimizer.log"
    physics_exit=_run(command,physics_log)
    metric_scale_status="not_run";metric_scale_exit=None;metric_scale_dir=None;metric_scale_log=None
    object_recall_status="not_run"
    object_recall_dir=None
    recall_exit=None
    if args.run_object_recall and qwen_status=="done":
        missed_count=len(json.loads(relation_response.read_text(encoding="utf-8")).get("missed_instance_candidates",[]))
        if missed_count==0:
            object_recall_status="no_missed_2d_proposals"
        else:
            if args.recall_assets_root is None or args.recall_scale_estimate is None:
                raise ValueError("--run-object-recall requires --recall-assets-root and --recall-scale-estimate")
            asset_root=args.recall_assets_root.resolve();object_recall_dir=out/"object_recall_candidate"
            baseline_root=asset_root.parent.parent
            recall_room_frame=baseline_root/"room_frame.json"
            if not recall_room_frame.is_file():recall_room_frame=room_frame
            recall_camera_poses=baseline_root/"camera_poses.json"
            if not recall_camera_poses.is_file():recall_camera_poses=camera_poses
            recall_command=[sys.executable,str(CODE/"promote_missed_instance_candidates.py"),
                "--qwen-response",str(relation_response),
                "--qwen-freeze",str(relation_response.with_suffix(relation_response.suffix+".freeze.json")),
                "--base-qwen",str(asset_root/"model_outputs"/"qwen"),
                "--base-sam3",str(asset_root/"model_outputs"/"sam3"),
                "--geometry",str(asset_root/"model_outputs"/"reconstruction_retry"/"geometry.npz"),
                "--room-frame",str(recall_room_frame),"--scale-estimate",str(args.recall_scale_estimate),
                "--camera-poses",str(recall_camera_poses),"--image-list",str(project_root/"inference_image_list.csv"),
                "--blind-root",str(project_root/"blind_input"),"--base-prediction",str(run_root/"predictions_v2_5.json"),
                "--base-associations",str(run_root/"instance_associations.json"),
                "--base-freeze",str(run_root/"FINAL_PREDICTIONS_FROZEN.json"),
                "--scale-route",str(run_root/"scale_route.json"),"--project-root",str(project_root),
                "--min-confidence",str(args.recall_min_confidence),"--min-free-mib",str(args.sam_min_free_mib),
                "--wait-for-gpu-seconds",str(int(max(0.0,args.sam_wait_hours)*3600)),
                "--out",str(object_recall_dir)]
            if args.sam_python is not None:recall_command.extend(["--sam-python",str(args.sam_python)])
            if args.association_python is not None:recall_command.extend(["--association-python",str(args.association_python)])
            tracks=project_root/"feature_pair_tracks.csv"
            if tracks.is_file():recall_command.extend(["--feature-tracks",str(tracks)])
            recall_log=out/"object_recall_worker.log"
            recall_exit=_run(recall_command,recall_log)
            object_recall_status="done" if recall_exit==0 else f"failed_exit_{recall_exit}"
    metric_predictions=(object_recall_dir/"predictions_v2_5_object_recall_candidate.json"
        if object_recall_status=="done" and object_recall_dir is not None
        else physics_dir/"predictions_v2_5_physics_candidate.json")
    if args.run_metric_scale and physics_exit==0 and object_recall_status not in {"failed_exit"} and not object_recall_status.startswith("failed_exit_"):
        metric_scale_dir=out/"metric_scale_candidate"
        metric_scale_log=out/"metric_scale.log"
        metric_command=[sys.executable,str(CODE/"v3_rl"/"run_metric_scale.py"),
            "--predictions",str(metric_predictions),"--out",str(metric_scale_dir),
            "--bootstrap",str(args.metric_bootstrap),"--viewer-project-root",str(project_root)]
        if args.metric_room_anchor_config is not None:
            metric_command.extend(["--room-anchor-config",str(args.metric_room_anchor_config.resolve())])
        if args.metric_room_scale_route is not None:
            metric_command.extend(["--room-scale-route",str(args.metric_room_scale_route.resolve())])
        v21_root=args.metric_v21_root.resolve() if args.metric_v21_root is not None else run_root
        metric_command.extend(["--v21-root",str(v21_root)])
        if args.metric_room_wall_config is not None:
            metric_command.extend(["--room-wall-config",str(args.metric_room_wall_config.resolve())])
        if args.metric_room_length_config is not None:
            metric_command.extend(["--room-length-config",str(args.metric_room_length_config.resolve())])
        if args.metric_v22_source is not None:
            metric_command.extend(["--v22-source",str(args.metric_v22_source.resolve())])
        if metric_furniture_priors is not None:
            metric_command.extend(["--furniture-priors",str(metric_furniture_priors)])
        if metric_evidence_input.is_file():
            metric_command.extend(["--qwen-scale-evidence",str(metric_evidence_input)])
        metric_scale_exit=_run(metric_command,metric_scale_log)
        metric_scale_status="done" if metric_scale_exit==0 else f"failed_exit_{metric_scale_exit}"
    elif args.run_metric_scale:
        metric_scale_status="skipped_upstream_candidate_failed"
    recall_ok=(recall_exit in (None,0))
    overall_ok=physics_exit==0 and recall_ok and (metric_scale_exit in (None,0))
    summary={"status":"DONE" if overall_ok else "RELATION_RECALL_OR_METRIC_SCALE_FAILED",
        "run_root":str(run_root),"output_dir":str(out),"relation_candidate_summary":relation_summary,
        "qwen_status":qwen_status,"qwen_response":str(relation_response) if qwen_status=="done" else None,
        "qwen_log":str(qwen_log) if args.run_qwen else None,"physics_exit_code":physics_exit,
        "scale_evidence_request":str(scale_request) if scale_request is not None else None,
        "scale_evidence_request_build_status":scale_request_build_status,
        "scale_evidence_out":str(scale_evidence_out) if scale_request is not None or args.scale_evidence_out is not None else None,
        "metric_scale_evidence_input":str(metric_evidence_input) if metric_evidence_input.is_file() else None,
        "scale_evidence_visibility_enrichment_status":visibility_enrichment_status,
        "metric_scale_status":metric_scale_status,"metric_scale_exit_code":metric_scale_exit,
        "metric_furniture_priors":str(metric_furniture_priors) if metric_furniture_priors else None,
        "metric_scale_dir":str(metric_scale_dir) if metric_scale_dir else None,
        "metric_scale_log":str(metric_scale_log) if metric_scale_log else None,
        "metric_scale_input_predictions":str(metric_predictions) if args.run_metric_scale and physics_exit==0 else None,
        "object_recall_status":object_recall_status,"object_recall_dir":str(object_recall_dir) if object_recall_dir else None,
        "physics_log":str(physics_log),"ground_truth_used":False,
        "source_sha256":{"relation_config":_sha256(args.relation_config),
                          "physics_config":_sha256(args.physics_config),
                          "base_freeze":_sha256(run_root/"FINAL_PREDICTIONS_FROZEN.json")}}
    summary_path=out/"scene_interaction_pipeline_summary.json"
    summary_path.write_text(json.dumps(summary,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(summary,ensure_ascii=False,indent=2))
    if physics_exit:return physics_exit
    if recall_exit not in (None,0):return recall_exit
    return metric_scale_exit or 0


if __name__=="__main__":raise SystemExit(main())
