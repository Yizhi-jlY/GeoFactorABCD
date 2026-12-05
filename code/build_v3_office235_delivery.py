"""Package one frozen V3 Office 235 result, matched errors, viewer, and model input images."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
from collections import Counter,defaultdict
from pathlib import Path
from statistics import median
from typing import Any


def _sha256(path:Path)->str:
    digest=hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b""):digest.update(block)
    return digest.hexdigest()


def _verify_prediction_package(root:Path)->tuple[dict[str,Any],str]:
    freeze_path=root/"FINAL_PREDICTIONS_FROZEN.json"
    sidecar=root/"FINAL_PREDICTIONS_FROZEN.sha256"
    if not freeze_path.is_file() or not sidecar.is_file():
        raise RuntimeError("frozen V3 evaluator input is required before delivery")
    freeze_sha=_sha256(freeze_path)
    if sidecar.read_text(encoding="ascii").split()[0]!=freeze_sha:
        raise RuntimeError("evaluator-input freeze SHA does not match its sidecar")
    freeze=json.loads(freeze_path.read_text(encoding="utf-8"))
    for item in freeze.get("prediction_files",[]):
        path=root/item["relative_path"]
        if not path.is_file() or path.stat().st_size!=item.get("bytes") or _sha256(path)!=item.get("sha256"):
            raise RuntimeError(f"frozen evaluator input changed: {item.get('relative_path')}")
    return freeze,freeze_sha


def _n(value:Any,digits:int=4)->str:
    try:
        x=float(value)
        return f"{x:.{digits}f}" if x==x else "—"
    except (TypeError,ValueError):
        return "—"


def _percentile(values:list[float],q:float)->float|None:
    if not values:return None
    ordered=sorted(float(value) for value in values)
    position=min(max(float(q),0.0),1.0)*(len(ordered)-1)
    lower=math.floor(position);upper=math.ceil(position)
    return ordered[lower]+(position-lower)*(ordered[upper]-ordered[lower])


def build_delivery(metric_root:Path,evaluator_input:Path,evaluator_output:Path,
                   project_root:Path,out:Path,run_root:Path,
                   interaction_root:Path|None=None,projection_root:Path|None=None)->dict[str,Any]:
    metric_root=metric_root.resolve();evaluator_input=evaluator_input.resolve()
    evaluator_output=evaluator_output.resolve();project_root=project_root.resolve()
    run_root=run_root.resolve();out=out.resolve()
    interaction_root=(interaction_root or (run_root/"interaction_v2")).resolve()
    projection_root=projection_root.resolve() if projection_root is not None else None
    if out.exists():raise FileExistsError(f"refusing to overwrite Office 235 delivery folder: {out}")
    freeze,freeze_sha=_verify_prediction_package(evaluator_input)
    eval_report_path=evaluator_output/"evaluation_report.json"
    eval_csv_path=evaluator_output/"furniture_dimensions_evaluated.csv"
    if not eval_report_path.is_file() or not eval_csv_path.is_file():
        raise FileNotFoundError("independent evaluator report and matched-axis CSV are required")
    evaluation=json.loads(eval_report_path.read_text(encoding="utf-8"))
    if evaluation.get("prediction_freeze_sha256")!=freeze_sha:
        raise RuntimeError("evaluator result does not match the frozen V3 prediction SHA")
    if evaluation.get("ground_truth_used_for_inference") is not False:
        raise RuntimeError("evaluator report does not confirm post-freeze, independent evaluation")
    metric_summary=json.loads((metric_root/"v3_metric_scale_summary.json").read_text(encoding="utf-8"))
    prediction=json.loads((metric_root/"predictions_metric.json").read_text(encoding="utf-8"))
    metric_freeze_path=metric_root/"V3_METRIC_PREDICTIONS_FROZEN.json"
    metric_freeze_sha=_sha256(metric_freeze_path)
    projection_summary={}
    projection_axis_stats={}
    if projection_root is not None:
        proj_freeze_path=projection_root/"PROJECTION_DIAGNOSTICS_FROZEN.json"
        proj_sidecar=projection_root/"PROJECTION_DIAGNOSTICS_FROZEN.sha256"
        if not proj_freeze_path.is_file() or not proj_sidecar.is_file():
            raise RuntimeError("frozen projection consistency diagnostic is required")
        proj_freeze_sha=_sha256(proj_freeze_path)
        if proj_sidecar.read_text(encoding="ascii").split()[0]!=proj_freeze_sha:
            raise RuntimeError("projection diagnostic freeze sidecar mismatch")
        proj_freeze=json.loads(proj_freeze_path.read_text(encoding="utf-8"))
        if proj_freeze.get("prediction_freeze_sha256")!=metric_freeze_sha:
            raise RuntimeError("projection diagnostic was computed from another V3 prediction freeze")
        for item in proj_freeze.get("files",[]):
            source=projection_root/item["path"]
            if not source.is_file() or source.stat().st_size!=item.get("bytes") or _sha256(source)!=item.get("sha256"):
                raise RuntimeError(f"projection diagnostic artifact changed: {item.get('path')}")
        projection_summary=json.loads((projection_root/"projection_consistency_summary.json").read_text(encoding="utf-8"))
        with (projection_root/"projection_by_edge.csv").open(encoding="utf-8-sig",newline="") as stream:
            edge_rows=list(csv.DictReader(stream))
        for axis in "LWH":
            group=[row for row in edge_rows if row.get("axis")==axis]
            visible=[row for row in group if row.get("status") in {"visible_matched","projection_mismatch"}]
            matched=sum(row.get("status")=="visible_matched" for row in visible)
            distances=[float(row["median_nearest_evidence_distance_px"]) for row in visible
                if row.get("median_nearest_evidence_distance_px") not in ("","None")]
            projection_axis_stats[axis]={"projectable_nonoccluded_edges":len(visible),
                "visible_match_rate":matched/max(len(visible),1),
                "median_nearest_evidence_distance_px":median(distances) if distances else None}
        object_axis_projection_stats={}
        for physical_id,axis in (("R01_cabinet_02","H"),("R01_cabinet_02","L"),
            ("R01_cabinet_04","H"),("R01_monitor_01","H"),("R01_whiteboard_02","H")):
            visible=[row for row in edge_rows if row.get("physical_object_id")==physical_id
                and row.get("axis")==axis and row.get("status") in {"visible_matched","projection_mismatch"}]
            matched=sum(row.get("status")=="visible_matched" for row in visible)
            distances=[float(row["median_nearest_evidence_distance_px"]) for row in visible
                if row.get("median_nearest_evidence_distance_px") not in ("","None")]
            object_axis_projection_stats[f"{physical_id}:{axis}"]={
                "visible_match_count":matched,"projectable_nonoccluded_edge_count":len(visible),
                "visible_match_rate":matched/max(len(visible),1),
                "median_nearest_evidence_distance_px":median(distances) if distances else None}
        total_visible=sum(x["projectable_nonoccluded_edges"] for x in projection_axis_stats.values())
        total_matched=sum(
            sum(row.get("status")=="visible_matched" for row in edge_rows
                if row.get("axis")==axis and row.get("status") in {"visible_matched","projection_mismatch"})
            for axis in "LWH")
        visible_distances=[float(row["median_nearest_evidence_distance_px"]) for row in edge_rows
            if row.get("status") in {"visible_matched","projection_mismatch"}
            and row.get("median_nearest_evidence_distance_px") not in ("","None")]
        projection_summary["package_projection_metrics"]={"diagnostic_freeze_sha256":proj_freeze_sha,
            "projectable_nonoccluded_edges":total_visible,
            "visible_edge_match_rate":total_matched/max(total_visible,1),
            "median_nearest_evidence_distance_px":median(visible_distances) if visible_distances else None,
            "p95_nearest_evidence_distance_px":_percentile(visible_distances,.95),
            "nearest_2d_evidence_distance_by_axis":projection_axis_stats,
            "selected_object_axis_diagnostics":object_axis_projection_stats}
    room_inputs=metric_summary.get("room_dimensions_m",{})
    objects=prediction.get("objects",[])
    by_pred={str(obj.get("physical_object_id")):obj for obj in objects}
    with eval_csv_path.open(encoding="utf-8-sig",newline="") as stream:
        evaluated=list(csv.DictReader(stream))
    matched_by_pred=defaultdict(list)
    for row in evaluated:
        matched_by_pred[str(row.get("prediction_physical_object_id",""))].append(row)

    out.mkdir(parents=True,exist_ok=False)
    if projection_root is not None:
        shutil.copytree(projection_root,out/"projection_diagnostics")
    image_dir=out/"input_images";image_dir.mkdir()
    image_list_path=project_root/"inference_image_list.csv"
    blind_root=project_root/"blind_input"
    image_manifest=[]
    with image_list_path.open(encoding="utf-8-sig",newline="") as stream:
        for index,row in enumerate(csv.DictReader(stream),1):
            rel=Path(row.get("normalized_path",""))
            source=blind_root/rel
            if not source.is_file():raise FileNotFoundError(f"model input image missing: {source}")
            delivery_name=f"{index:03d}_{rel.name}"
            destination=image_dir/delivery_name;shutil.copy2(source,destination)
            expected=row.get("normalized_sha256")
            if expected and _sha256(destination)!=expected:
                raise RuntimeError(f"copied model input checksum mismatch: {rel}")
            image_manifest.append({"index":index,"observation_id":row.get("observation_id"),
                "source_kind":row.get("source_kind"),"original_path":row.get("original_path"),
                "model_input_relative_path":row.get("normalized_path"),
                "delivery_relative_path":f"input_images/{delivery_name}",
                "normalized_sha256":_sha256(destination)})
    with (out/"input_image_manifest.csv").open("w",newline="",encoding="utf-8-sig") as stream:
        fields=["index","observation_id","source_kind","original_path","model_input_relative_path",
            "delivery_relative_path","normalized_sha256"]
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(image_manifest)

    comparisons=[]
    for pred_id,obj in by_pred.items():
        dimensions=obj.get("estimated_dimensions_m") or {}
        axes={axis:{"prediction_m":None,"ground_truth_m":None,"prediction_axis":None,
                    "absolute_error_cm":None,"relative_error_percent":None,"ground_truth_object_id":None}
              for axis in "LWH"}
        for row in matched_by_pred.get(pred_id,[]):
            gt_axis=str(row.get("measurement_axis","")).upper()
            if gt_axis not in axes:continue
            axes[gt_axis]={"prediction_m":row.get("prediction_m"),
                "ground_truth_m":row.get("ground_truth_m"),
                "prediction_axis":row.get("prediction_axis"),
                "absolute_error_cm":row.get("absolute_error_cm"),
                "relative_error_percent":row.get("relative_error_percent"),
                "ground_truth_object_id":row.get("physical_object_id")}
        comparison={"physical_object_id":pred_id,"category":obj.get("category"),"name":obj.get("name"),
            "estimated_L_m":dimensions.get("L"),"estimated_W_m":dimensions.get("W"),
            "estimated_H_m":dimensions.get("H"),"scale_source":obj.get("scale_source",prediction.get("scale_source")),
            "scale_confidence":obj.get("scale_confidence",prediction.get("scale_confidence"))}
        for axis,row in axes.items():
            comparison.update({f"GT_{axis}_m":row["ground_truth_m"],
                f"pred_axis_for_GT_{axis}":row["prediction_axis"],
                f"pred_for_GT_{axis}_m":row["prediction_m"],
                f"abs_error_{axis}_cm":row["absolute_error_cm"],
                f"relative_error_{axis}_percent":row["relative_error_percent"],
                f"ground_truth_object_id_{axis}":row["ground_truth_object_id"]})
        comparisons.append(comparison)
    comparison_path=out/"furniture_predictions_and_errors.csv"
    if comparisons:
        with comparison_path.open("w",newline="",encoding="utf-8-sig") as stream:
            fields=list(comparisons[0].keys());writer=csv.DictWriter(stream,fieldnames=fields)
            writer.writeheader();writer.writerows(comparisons)
    shutil.copy2(eval_csv_path,out/"matched_axis_errors.csv")
    shutil.copy2(eval_report_path,out/"independent_evaluation_summary.json")
    object_map_path=evaluator_output/"ground_truth_object_map.csv"
    if object_map_path.is_file():
        shutil.copy2(object_map_path,out/"ground_truth_object_mapping_audit.csv")
    for name in ("FINAL_PREDICTIONS_FROZEN.json","FINAL_PREDICTIONS_FROZEN.sha256",
                 "candidate_v3_evaluation_provenance.json","furniture_dimensions.csv",
                 "room_reconstruction.json","instance_associations.json"):
        source=evaluator_input/name
        if source.is_file():shutil.copy2(source,out/name)
    for name in ("predictions_metric.json","object_metric_dimensions.json","object_axis_segments_metric.json",
                 "scale_route.json","scale_fusion_diagnostics.json","v3_metric_scale_summary.json",
                 "V3_METRIC_PREDICTIONS_FROZEN.json","V3_METRIC_PREDICTIONS_FROZEN.sha256",
                 "viewer_v3_metric.html","viewer_v3_metric_manifest.json"):
        source=metric_root/name
        if source.is_file():shutil.copy2(source,out/name)
    for source,name in ((run_root/"metric_anchor_config_office235_v3.yaml","metric_anchor_config_office235_v3.yaml"),
        (run_root/"V3_OFFICE235_FINAL_RUN_MANIFEST_v4.json","V3_OFFICE235_FINAL_RUN_MANIFEST.json"),
        (run_root/"V3_OFFICE235_FINAL_RUN_MANIFEST.json","V3_OFFICE235_FIRST_PASS_ROOM_ONLY_MANIFEST.json"),
        (run_root/"rl_candidate_v4_final_status.txt","rl_candidate_v4_final_status.txt"),
        (run_root/"qwen_model_selection_v4_final.txt","qwen_model_selection_v4_final.txt"),
        (run_root/"rl_grpo_candidate_v4"/"V3_GRPO_TRAINING_MANIFEST.json","V3_GRPO_TRAINING_MANIFEST.json"),
        (run_root/"rl_public_holdout_eval_v4_retry"/"PUBLIC_HOLDOUT_EVALUATION.json",
            "PUBLIC_HOLDOUT_EVALUATION.json"),
        (run_root/"rl_public_split_v1"/"SPLIT_MANIFEST.json","PUBLIC_TRAIN_SPLIT_MANIFEST.json")):
        if source.is_file():shutil.copy2(source,out/name)
    selected_adapter=(run_root/"qwen_model_selection_v4_final.txt").is_file() and \
        (run_root/"qwen_model_selection_v4_final.txt").read_text().strip()=="promote_public_holdout_passing_adapter"
    if selected_adapter:
        adapter_source=run_root/"rl_grpo_candidate_v4"/"adapter"
        adapter_dest=out/"rl_adapter";adapter_dest.mkdir()
        for name in ("adapter_config.json","adapter_model.safetensors","README.md"):
            source=adapter_source/name
            if source.is_file():shutil.copy2(source,adapter_dest/name)
    interaction=interaction_root
    qwen_raw_path=interaction/"relation_evidence"/"qwen_scene_relations.json"
    qwen_completed_path=interaction/"relation_evidence"/"qwen_scene_relations_completed.json"
    qwen_path=qwen_completed_path if qwen_completed_path.is_file() else qwen_raw_path
    adapter_metric_evidence=interaction/"relation_evidence"/"qwen_scale_evidence_metric_input.json"
    reconciled_scale_evidence=(metric_root.parent/"relation_evidence"/
        "qwen_scale_evidence_base_selection_metric_input.json")
    metric_evidence_input=(reconciled_scale_evidence if reconciled_scale_evidence.is_file()
        else adapter_metric_evidence)
    for source,name in (
        (interaction/"scene_interaction_pipeline_summary.json","scene_interaction_pipeline_summary.json"),
        (qwen_path,"qwen_scene_relations.json"),
        (qwen_raw_path,"qwen_scene_relations_raw.json"),
        (interaction/"relation_evidence"/"qwen_scene_relations.json.freeze.json","qwen_scene_relations.json.freeze.json"),
        (interaction/"relation_evidence"/"qwen_scene_relations.json.freeze.sha256","qwen_scene_relations.json.freeze.sha256"),
        (interaction/"classification_recovery"/"qwen_classification_recovery.json","qwen_classification_recovery.json"),
        (interaction/"relation_evidence"/"qwen_scene_relations_completed.json.freeze.json",
            "qwen_scene_relations_completed.json.freeze.json"),
        (interaction/"relation_evidence"/"qwen_scene_relations_completed.json.freeze.sha256",
            "qwen_scene_relations_completed.json.freeze.sha256"),
        (interaction/"relation_evidence"/"qwen_scale_evidence.json","qwen_scale_evidence_raw.json"),
        (interaction/"relation_evidence"/"qwen_scale_evidence.json.freeze.json","qwen_scale_evidence_raw.json.freeze.json"),
        (interaction/"relation_evidence"/"qwen_scale_evidence.json.freeze.sha256","qwen_scale_evidence_raw.json.freeze.sha256"),
        (interaction/"relation_evidence"/"scale_evidence_request_v3.json","scale_evidence_request.json"),
        (metric_evidence_input,"qwen_scale_evidence_metric_input.json"),
        (metric_evidence_input.with_suffix(metric_evidence_input.suffix+".freeze.json"),
            "qwen_scale_evidence_metric_input.json.freeze.json"),
        (metric_evidence_input.with_suffix(metric_evidence_input.suffix+".freeze.sha256"),
            "qwen_scale_evidence_metric_input.json.freeze.sha256"),
        (adapter_metric_evidence,"qwen_scale_evidence_adapter_selection_input.json"),
        (interaction/"relation_evidence"/"qwen_generation.jsonl","qwen_generation.jsonl"),
        (interaction/"relation_evidence"/"qwen_worker.log","qwen_worker.log"),
        (interaction/"physics_candidate"/"PHYSICS_CANDIDATE_FROZEN.json","PHYSICS_CANDIDATE_FROZEN.json"),
        (interaction/"physics_candidate"/"PHYSICS_CANDIDATE_FROZEN.sha256","PHYSICS_CANDIDATE_FROZEN.sha256"),
        (interaction/"physics_candidate"/"scene_physics_optimization_report.json","physics_optimization_report.json")):
        if source.is_file():shutil.copy2(source,out/name)
    if not (out/"qwen_scale_evidence_metric_input.json").is_file():
        fallback=run_root/"interaction_v3_metric"/"relation_evidence"
        for name in ("qwen_scale_evidence_metric_input.json",
                     "qwen_scale_evidence_metric_input.json.freeze.json",
                     "qwen_scale_evidence_metric_input.json.freeze.sha256"):
            source=fallback/name
            if source.is_file():shutil.copy2(source,out/name)

    furniture=evaluation.get("furniture_dimensions",{})
    overall=furniture.get("metrics_all_axes",{})
    by_axis=furniture.get("metrics_by_ground_truth_axis",{})
    identity=evaluation.get("identity_mapping_audit",{})
    skip_reasons=Counter(row.get("reason","unknown") for row in furniture.get("skipped",[]))
    qwen_doc=json.loads(qwen_path.read_text(encoding="utf-8")) if qwen_path.is_file() else {}
    qwen_views=qwen_doc.get("per_view",qwen_doc.get("views",[]))
    if isinstance(qwen_views,dict):qwen_views=list(qwen_views.values())
    if not isinstance(qwen_views,list):qwen_views=[]
    class_ids={str(row.get("physical_object_id")) for view in qwen_views if isinstance(view,dict)
        for row in view.get("object_classifications",[]) if isinstance(row,dict) and row.get("physical_object_id")}
    relation_count=sum(len(view.get("relations",[])) for view in qwen_views if isinstance(view,dict))
    merged_relation_count=qwen_doc.get("n_relations",relation_count)
    missed_count=sum(len(view.get("missed_instance_candidates",[])) for view in qwen_views if isinstance(view,dict))
    rows=[]
    for axis in "LWH":
        metric=by_axis.get(axis,{})
        rows.append(f"| {axis} | {metric.get('n',0)} | {_n(metric.get('MAE'))} m | "
            f"{_n(metric.get('MAPE_percent'),2)}% | {_n(metric.get('RMSE'))} m |")
    object_rows=[]
    for row in comparisons:
        object_rows.append("| {id} | {cat} | {pred} | {gt} | {err} |".format(
            id=row["physical_object_id"],cat=row.get("category") or "—",
            pred=" × ".join(_n(row.get(f"estimated_{axis}_m"),3) for axis in "LWH"),
            gt=" × ".join(_n(row.get(f"GT_{axis}_m"),3) for axis in "LWH"),
            err=" / ".join(_n(row.get(f"abs_error_{axis}_cm"),1) for axis in "LWH")))
    selected=len(metric_summary.get("qwen_selected_object_ids",[]))
    viewer="viewer_v3_metric.html" if (out/"viewer_v3_metric.html").is_file() else None
    projection=projection_summary.get("package_projection_metrics",{})
    projection_axis_table=[]
    for axis in "LWH":
        item=projection.get("nearest_2d_evidence_distance_by_axis",{}).get(axis,{})
        projection_axis_table.append(f"| {axis} | {item.get('projectable_nonoccluded_edges',0)} | "
            f"{_n(item.get('visible_match_rate')*100 if item.get('visible_match_rate') is not None else None,1)}% | "
            f"{_n(item.get('median_nearest_evidence_distance_px'),1)} px |")
    selected_object_projection=[]
    for key,item in projection.get("selected_object_axis_diagnostics",{}).items():
        selected_object_projection.append(f"| {key} | {item.get('visible_match_count')}/{item.get('projectable_nonoccluded_edge_count')} | "
            f"{_n(item.get('visible_match_rate')*100 if item.get('visible_match_rate') is not None else None,1)}% | "
            f"{_n(item.get('median_nearest_evidence_distance_px'),1)} px |")
    projection_example=projection_root/"projection_overlays"/"still_still_IMG_20261201_155603_projected.jpg" if projection_root else None
    projection_example_link=("示例：[查看 155603 视角的投影叠加图]"
        "(projection_diagnostics/projection_overlays/still_still_IMG_20261201_155603_projected.jpg)。"
        if projection_example and projection_example.is_file() else "")
    projection_section=(f"""## 三维线段投影到照片的诊断

投影输入来自冻结 V3 3D 框/轴线、相机内外参、VGGT 相机空间深度遮挡图、RGB Canny 边缘和 SAM 掩膜边界。共检查 {projection_summary.get('projected_edge_observation_count',0)} 个线段视角观测；只在画面内且未判为遮挡的边上计算可见匹配率。

- 可见且非遮挡边：{projection.get('projectable_nonoccluded_edges',0)}；其中贴近 RGB 边缘或 SAM 边界的比例 **{_n((projection.get('visible_edge_match_rate') or 0)*100,1)}%**。
- 到最近图像边缘/掩膜边界的中位残差 **{_n(projection.get('median_nearest_evidence_distance_px'),1)} px**，P95 **{_n(projection.get('p95_nearest_evidence_distance_px'),1)} px**。
- 这是相对 VGGT 坐标系中的投影一致性量，不是米制误差。统一改变 m/VGGT-unit 比例不会改变像素投影；投影偏差更可能来自 3D 中心/轴/范围、相机姿态、2D 掩膜/边缘或对象关联。

| 轴 | 可见、非遮挡边数 | 图像边界匹配率 | 中位残差 |
|---|---:|---:|---:|
{chr(10).join(projection_axis_table)}

| 对象/轴 | 匹配边 / 可比较边 | 匹配率 | 中位残差 |
|---|---:|---:|---:|
{chr(10).join(selected_object_projection)}

逐视角叠加照片与逐线段 CSV 见 projection_diagnostics/，其中每条线保留投影像素坐标、status、遮挡率和匹配分数。{projection_example_link}低匹配不单独证明 3D 坐标错误：某些 OBB 边在真实照片里本来不可见或没有明显纹理边缘。
""" if projection_summary else "")
    report=f"""# Office 235 · GeoFactor V3 米制结果

## 标定输入与总体结果

- 房间长：**{_n(room_inputs.get('room_length'),3)} m**（房间局部 x 轴）；房间宽：**{_n(room_inputs.get('room_width'),3)} m**（垂直的房间局部 y 轴）。两者是用户提供的校准输入，不作为独立准确率目标。
- V3 融合路线：{metric_summary.get('route_family')}；比例尺：**{_n(metric_summary.get('scale_m_per_vggt_unit'),5)} m/VGGT unit**，95% 区间 **{_n((metric_summary.get('scale_ci95') or [None,None])[0],5)}–{_n((metric_summary.get('scale_ci95') or [None,None])[1],5)}**，置信度 **{metric_summary.get('scale_confidence')}**。
- 输入图像视角：**{len(image_manifest)}**；V3 预测对象：**{len(objects)}**；Qwen 逐视角关系观察 **{relation_count}** 条、跨视角合并 **{merged_relation_count}** 条；交叉视角分类到的唯一物体：**{len(class_ids)}**；未关联目标框建议：**{missed_count}**；Qwen 选入家具先验的唯一对象：**{selected}**。
- 冻结的 evaluator 输入 SHA-256：{freeze_sha}。家具误差来自预测冻结后运行的独立 evaluator；没有用这些误差调参。
- 房间长宽误差不报告，因为这两项数值参与了尺度标定。
- 身份映射审核：{identity.get('confirmed_unique_mappings',0)} 个确认的一对一映射，{identity.get('ambiguous_or_unmatched_mappings',0)} 个有歧义或未匹配；可测轴按同物体、同轴、完整、无歧义规则筛选。

## 独立 evaluator 结果

总体：n={overall.get('n',0)}；MAE={_n(overall.get('MAE'))} m；MAPE={_n(overall.get('MAPE_percent'),2)}%；RMSE={_n(overall.get('RMSE'))} m。

| 地面真值轴 | n | MAE | MAPE | RMSE |
|---|---:|---:|---:|---:|
{chr(10).join(rows)}

MAPE 定义为各匹配轴 abs(prediction - ground_truth) / abs(ground_truth) × 100% 的算术平均。只纳入身份确认、测量完整且无歧义的同物体同轴记录；未纳入项和原因见 independent_evaluation_summary.json。

跳过的 evaluator 行数（按原因）：{dict(skip_reasons)}。身份对应的详细审核见 ground_truth_object_mapping_audit.csv。

## 每个预测物体

估计列是近似米制 L×W×H；“真实值”只在 evaluator 有确认且完整的轴时出现。误差按 GT 的 L/W/H 轴排列；如允许 L/W 交换，furniture_predictions_and_errors.csv 还记录用于比较的预测轴。

| 预测物体 ID | 类别 | 估计 L×W×H (m) | 可评 GT L×W×H (m) | GT 轴绝对误差 (cm), L/W/H |
|---|---|---:|---:|---:|
{chr(10).join(object_rows)}

可逐轴检查的匹配行见 matched_axis_errors.csv；全部预测对象见 furniture_predictions_and_errors.csv。

{projection_section}

## 输入图像清单

原始模型输入图像已平铺整理在 input_images/，文件名映射、原始相对路径及 SHA-256 见 input_image_manifest.csv。

## 三维展示

{f'[打开独立 3D Viewer]({viewer})' if viewer else '本轮未生成 Viewer。'} Viewer 为完整 WebGL 3D 展示，包含米制估计标签；页面标注的房间输入是 {_n(room_inputs.get('room_length'),3)} m × {_n(room_inputs.get('room_width'),3)} m。

## 数据隔离与状态

- Office 235 的软尺测量表、测量照片及 sealed evaluator 数据未进入推理、训练或参数选择。
- Qwen 家具尺寸范围来自 Qwen3-VL 一般知识询问，不是实测统计；最终家具数值由 Qwen 范围、VGGT 相对边长、房间锚定和确定性融合器计算。
- 本文件夹中的 raw Qwen/物理候选与冻结清单保留过程证据；input_images/ 只包含模型实际读取的 23 张归一化视角图像。
"""
    report_path=out/"README_Office235_V3.md"
    report_path.write_text(report,encoding="utf-8")
    manifest={"schema_version":"1.0","status":"OFFICE235_V3_DELIVERY_PACKAGED",
        "prediction_freeze_sha256":freeze_sha,"input_image_count":len(image_manifest),
        "predicted_object_count":len(objects),"matched_axis_count":overall.get("n",0),
        "independent_evaluation_used_for_parameter_tuning":False,
        "files":[{"path":p.relative_to(out).as_posix(),"bytes":p.stat().st_size,"sha256":_sha256(p)}
            for p in sorted(out.rglob("*")) if p.is_file()]}
    manifest_path=out/"DELIVERY_MANIFEST.json"
    manifest_path.write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    (out/"DELIVERY_MANIFEST.sha256").write_text(
        f"{_sha256(manifest_path)}  {manifest_path.name}\n",encoding="ascii")
    return {"status":manifest["status"],"delivery_dir":str(out),"prediction_freeze_sha256":freeze_sha,
        "input_image_count":len(image_manifest),"predicted_object_count":len(objects),
        "matched_axis_count":overall.get("n",0),"viewer_file":str(out/"viewer_v3_metric.html"),
        "report_file":str(report_path)}


def main()->int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metric-root",type=Path,required=True)
    parser.add_argument("--evaluator-input",type=Path,required=True)
    parser.add_argument("--evaluator-output",type=Path,required=True)
    parser.add_argument("--project-root",type=Path,required=True)
    parser.add_argument("--run-root",type=Path,required=True)
    parser.add_argument("--interaction-root",type=Path,default=None)
    parser.add_argument("--projection-root",type=Path,default=None,
        help="Frozen V3 3D-to-2D reprojection diagnostics to include in the delivery package")
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    print(json.dumps(build_delivery(args.metric_root,args.evaluator_input,args.evaluator_output,
        args.project_root,args.out,args.run_root,args.interaction_root,args.projection_root),
        ensure_ascii=False,indent=2))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
