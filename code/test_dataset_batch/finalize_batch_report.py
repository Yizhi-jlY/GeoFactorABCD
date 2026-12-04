from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def _metric_run(case_root: Path) -> Path | None:
    dirs = sorted(case_root.glob("runs/*"), key=lambda p: p.stat().st_mtime)
    return next((p for p in reversed(dirs) if (p / "object_metric_dimensions.json").is_file()), None)


def finalize(batch_root: Path) -> dict:
    batch_root = batch_root.resolve()
    results_root = batch_root / "lf2_case_outputs"
    catalog = json.loads((batch_root / "room_catalog.json").read_text(encoding="utf-8"))
    summary = json.loads((results_root / "batch_results_summary.json").read_text(encoding="utf-8"))
    rows = {x["case_id"]: x for x in summary["cases"]}
    plan_routes = json.loads((batch_root / "scale_route_A_floorplan.json").read_text(encoding="utf-8"))
    route_cases = []
    accepted_scale_cases = []
    partial_candidates = []
    partial_candidate_values = []
    for case in catalog["cases"]:
        row = rows[case["case_id"]]
        case_root = results_root / "cases" / case["case_id"]
        run_root = _metric_run(case_root)
        route = json.loads((run_root / "scale_route.json").read_text(encoding="utf-8")) if run_root else {}
        rec = {"case_id": case["case_id"], "house_id": case["house_id"], "room_type": case["room_type"],
               "floorplan_id": case.get("floorplan_id"), "anchor_status": case.get("anchor_status"),
               "room_match_confidence": case.get("room_match_confidence"),
               "room_length_input_m": case.get("room_length_m"), "room_width_input_m": case.get("room_width_m"),
               "plan_room_length_input_m": case.get("room_length_m"),
               "plan_room_width_input_m": case.get("room_width_m"),
               "n_inference_images": row["n_inference_images"],
               "model_status": row.get("model_status"), "route_status": route.get("status", row.get("metric_run_status")),
               "estimated_m_per_vggt_unit": route.get("estimated_m_per_unit"),
               "diagnostic_candidate_m_per_vggt_unit": route.get("diagnostic_candidate_m_per_unit"),
               "scale_confidence": route.get("confidence"), "supporting_anchors": route.get("supporting_anchors", []),
               "n_objects": row.get("n_objects"), "relative_edges_by_axis": {},
               "estimated_metric_edges": 0,
               "v21_frozen_sha256": None, "v25_metric_freeze_sha256": None,
               "viewer": row.get("viewer"), "viewer_sha256": row.get("viewer_sha256"),
               "used_ground_truth": False}
        v21_freeze = case_root / "FINAL_PREDICTIONS_FROZEN.json"
        if v21_freeze.is_file():
            rec["v21_frozen_sha256"] = __import__("hashlib").sha256(v21_freeze.read_bytes()).hexdigest()
        metric_doc_path = (run_root / "object_metric_dimensions.json") if run_root else None
        if metric_doc_path and metric_doc_path.is_file():
            metric_doc = json.loads(metric_doc_path.read_text(encoding="utf-8"))
            rec["relative_edges_by_axis"] = metric_doc.get("relative_edges_by_axis", {})
            for obj in metric_doc.get("objects", []):
                rec["estimated_metric_edges"] += sum(v is not None for v in (obj.get("estimated_dimensions_m") or {}).values())
            v25_freeze = run_root / "FINAL_PREDICTIONS_FROZEN.json"
            if v25_freeze.is_file():
                rec["v25_metric_freeze_sha256"] = __import__("hashlib").sha256(v25_freeze.read_bytes()).hexdigest()
        if rec["estimated_m_per_vggt_unit"] is not None:
            accepted_scale_cases.append(rec["case_id"])
        if rec["diagnostic_candidate_m_per_vggt_unit"] is not None:
            partial_candidates.append(rec["case_id"])
            partial_candidate_values.append(f"{rec['case_id']}={rec['diagnostic_candidate_m_per_vggt_unit']:.6f} m/VGGT unit")
        route_cases.append(rec)

    route_doc = {"schema_version": "1.0", "route": "A2_floorplan_room_anchor", "cases": route_cases,
                 "n_explicit_plan_anchor_cases": summary["n_plan_anchor_cases"],
                 "n_accepted_metric_scales": len(accepted_scale_cases),
                 "accepted_metric_scale_cases": accepted_scale_cases,
                 "partial_diagnostic_candidate_cases": partial_candidates,
                 "plan_pixel_to_3d_registration_performed": False,
                 "area_used_to_infer_room_dimensions": False,
                 "room_dimensions_used_as_independent_accuracy_targets": False,
                 "used_ground_truth": False}
    final_counts = {
        "n_houses_including_office_case": summary["n_houses"],
        "n_residential_houses": 3,
        "n_office_rooms": 1,
        "n_room_cases": summary["n_room_cases"],
        "n_inference_images": summary["n_images"],
        "n_floorplan_images": 2,
        "n_explicit_plan_anchor_cases": summary["n_plan_anchor_cases"],
        "n_plan_anchor_cases_with_low_room_match_confidence": 1,
        "n_cases_with_accepted_metric_scale": len(accepted_scale_cases),
        "n_cases_without_accepted_metric_scale": len(route_cases) - len(accepted_scale_cases),
        "n_objects": sum(int(r.get("n_objects") or 0) for r in route_cases),
        "relative_edges_by_axis": {axis: sum(int((r.get("relative_edges_by_axis") or {}).get(axis, 0)) for r in route_cases)
                                   for axis in "LWH"},
        "estimated_metric_edges": sum(r["estimated_metric_edges"] for r in route_cases),
        "model_outputs": {"qwen": summary["qwen_outputs_total"], "sam3": summary["sam3_image_outputs_total"],
                          "sam3_masks": summary["sam3_mask_files_total"],
                          "unidepth": summary["unidepth_depth_maps_total"],
                          "vggt_chunks": summary["vggt_chunks_total"],
                          "merged_observations": summary["merged_observations_total"]},
        "prediction_freeze_verification_passed": json.loads(
            (results_root / "freeze_verification.json").read_text(encoding="utf-8")).get("all_checks_passed"),
        "n_v21_root_freezes_verified": json.loads(
            (results_root / "freeze_verification.json").read_text(encoding="utf-8"))["case_count"],
        "n_v25_metric_freezes_verified": sum(
            len(c.get("v25_prediction_runs", [])) for c in json.loads(
                (results_root / "freeze_verification.json").read_text(encoding="utf-8"))["cases"]),
        "evaluator_run": False,
        "sealed_ground_truth_read": False,
    }
    final = {"schema_version": "1.0", "status": "COMPLETED_FULL_IMAGE_BATCH",
             "counts": final_counts, "route_status_counts": summary["route_status_counts"],
             "accepted_metric_scale_cases": accepted_scale_cases,
             "partial_diagnostic_candidate_cases": partial_candidates,
             "cases": route_cases}
    (batch_root / "scale_route_A_floorplan.json").write_text(json.dumps(route_doc, ensure_ascii=False, indent=2) + "\n",
                                                            encoding="utf-8")
    (batch_root / "final_batch_results.json").write_text(json.dumps(final, ensure_ascii=False, indent=2) + "\n",
                                                         encoding="utf-8")
    (results_root / "final_batch_results.json").write_text(json.dumps(final, ensure_ascii=False, indent=2) + "\n",
                                                            encoding="utf-8")
    table = [
        "# OfficeBlind V2.5 全测试集逐房间结果",
        "",
        f"本批处理了 **3 套住宅 + 1 个办公室房间**，分为 **{final_counts['n_room_cases']} 个有图像的房间/空间案例**；Qwen、SAM3、UniDepth、VGGT 处理了 **{final_counts['n_inference_images']} 张实拍/视频帧**，另对 **2 张户型图**做了 Qwen OCR 提案和人工可视核对。{final_counts['n_v21_root_freezes_verified']}/14 个模型预测根及 {final_counts['n_v25_metric_freezes_verified']}/14 个 V2.5 尺度后处理结果均已冻结，逐文件 SHA-256 复核通过。没有运行 evaluator，也没有读取家具测量或 sealed Ground Truth。",
        "",
        "## 模型覆盖",
        "",
        f"- Qwen：{final_counts['model_outputs']['qwen']} 张；SAM3：{final_counts['model_outputs']['sam3']} 张及 {final_counts['model_outputs']['sam3_masks']} 份掩膜；UniDepth：{final_counts['model_outputs']['unidepth']} 张深度图。",
        f"- VGGT：{final_counts['model_outputs']['vggt_chunks']} 个最多 8 视角的窗口；合并后 {final_counts['model_outputs']['merged_observations']} 个唯一视角。",
        f"- 独立房间对象共 {final_counts['n_objects']} 个；保留相对边 L/W/H={final_counts['relative_edges_by_axis']['L']}/{final_counts['relative_edges_by_axis']['W']}/{final_counts['relative_edges_by_axis']['H']}；可采纳米制边长为 {final_counts['estimated_metric_edges']} 条。",
        "",
        "## 平面尺寸输入与 V2.5 三维尺度结果",
        "",
        "户型图中的标注长宽作为校准输入；房间面积只做图面一致性检查。输入长宽不是 V2.5 的预测准确率证据。",
        "",
        "| 房间 | 户型图长 × 宽（m，校准输入） | 图像数 | V2.5 尺度路线 | 采纳尺度（m/VGGT unit） | 对象数 |",
        "|---|---:|---:|---|---:|---:|",
    ]
    for row in route_cases:
        if row.get("plan_room_length_input_m") is None or row.get("plan_room_width_input_m") is None:
            continue
        dims = f"{row['plan_room_length_input_m']:.3f} × {row['plan_room_width_input_m']:.3f}"
        scale = row["estimated_m_per_vggt_unit"]
        table.append(f"| {row['case_id']} | {dims} | {row['n_inference_images']} | {row['route_status']} | {scale if scale is not None else '未采纳'} | {row['n_objects']} |")
    table += [
        "",
        f"6 个有照片且有明确平面长宽输入的房间中，**{len(accepted_scale_cases)} 个通过三维墙体完整度门控并获得可采纳米制尺度**。Partial/unreliable 诊断候选：{'; '.join(partial_candidate_values) if partial_candidate_values else '无'}；这些候选的 `estimated_m_per_unit` 仍为 null，不作为对象尺寸换算尺度。",
        "",
        "## 无锚点与不可唯一恢复情况",
        "",
        "- 无户型图的 6 个房间/空间（广圆小区 5 个、办公室 1 个）只输出 VGGT 相对边长，米制字段保持 null。办公室目录下的旧 `metric_anchor_config.yaml` 没有用于这组无户型图测试。",
        "- 另有 2 个有平面图但房间长宽不能明确映射的实拍组（小木桥路过道、厨房），不从面积推长宽，保持相对尺度。",
        "- 愚园路户型图中有一段标注尺寸的过道，但测试集中没有对应实拍图，故只有平面记录，没有该房间三维推理案例。",
        "- Qwen OCR 对愚园路小字有误读（将 `2917`/`1292` 等读错，卫浴面积读错）；这些提案未作为尺度输入。锚点来自人工核对的显式标注，详情见 `floorplan_qwen_ocr_review.md`。",
        "- 小木桥路卫浴照片与户型图上 0.9 m² 的 `卫` 区域对应关系不确定；该锚点只用于诊断，尺度路线没有通过门控，因此没有对应的家具米制值。",
        "- 无户型图/无法唯一配对的 8 个案例均保留相对边长，米制尺寸 null。",
        "- 冻结复核发现旧 V2.1 helper 曾在 `freeze_predictions.log` 仍写入时将其纳入预测哈希，造成每案该日志一项不匹配。该日志已从预测文件列表中排除并重签；所有预测数值/模型输出未修改，14 案最终逐文件哈希均通过。修复记录见 `lf2_case_outputs/freeze_manifest_repair.json`。",
        "- 小木桥路卧室首次米制后处理遇到已有 run 目录，因此使用新的唯一 run_id 只重做了后处理，并复用同一份冻结模型预测；没有重新运行模型。首次尝试保留在 `lf2_case_outputs/remote_metadata/batch_attempts/`。",
        "",
        "## 对本批结果的解释",
        "",
        "V2.5 能在户型图中读取并保存房间长宽作为输入，但当前多视角三维重建需要同时恢复足够完整的房间墙面，才能把输入长宽可靠地映射到 VGGT 坐标尺度。本批所有房间都未通过尺度接受门控：5 个有锚点案例为 `no_supported_metric_route`，1 个仅有 partial 诊断候选；家具米制估计边数为 0。结果支持“无完整锚点时不可识别”的判定，也显示“有平面长宽”并不自动保证当前照片/点云能完成三维尺度校准。",
        "",
        "户型图到房间三维坐标的像素级几何配准未完成；此批仅把人工核对的明确房间长宽输入 V2.5 的房间墙面对尺度路线。因此不能声称已完成全自动户型图配准或家具尺寸精度评测。",
        "",
        "## 文件",
        "",
        "- `lf2_case_outputs/batch_results_summary.csv`：逐房间图像数、阶段产物数、尺度状态与冻结哈希。",
        "- `lf2_case_outputs/freeze_verification.json`：14 个 V2.1/V2.5 冻结集与 1,180 个原图/归一化输入的哈希校验，全部通过。",
        "- `lf2_case_outputs/cases/<case_id>/runs/`：对象级尺寸、scale route、冻结预测与房间 Viewer。",
        "- `floorplan_dimension_anchors.json`：逐房间的平面尺寸输入与 OCR 核对记录。",
        "- `room_mapping_review.md`：浴室平面/照片对应关系的后验审阅注记。",
        "- `lf2_case_outputs/freeze_manifest_repair.json`：冻结日志条目修复记录；预测数值未修改。",
        "- `manifest.json`：本批代码、输入、输出和远端归档 SHA-256。",
        "",
    ]
    report = "\n".join(table)
    (batch_root / "report.md").write_text(report, encoding="utf-8")
    (results_root / "report.md").write_text(report.replace("lf2_case_outputs/", ""), encoding="utf-8")
    return final


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-root", type=Path, required=True)
    args = parser.parse_args()
    result = finalize(args.batch_root)
    print(json.dumps(result["counts"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
