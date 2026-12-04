from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from typing import Any

from metric_scale.common import read_json, sha256_file, write_json


def summarize(run_root: Path, evaluator_report: Path) -> dict[str, Any]:
    run_root = run_root.resolve()
    evaluator_report = evaluator_report.resolve()
    frozen = read_json(run_root / "FINAL_PREDICTIONS_FROZEN.json")
    changed = []
    for item in frozen.get("prediction_files", []):
        path = run_root / item["relative_path"]
        if not path.is_file() or path.stat().st_size != item["bytes"] or sha256_file(path) != item["sha256"]:
            changed.append(item["relative_path"])
    if changed:
        raise RuntimeError(f"frozen prediction hashes changed after evaluator: {changed}")
    report = read_json(evaluator_report)
    furniture = report.get("furniture_dimensions", {})
    skipped = furniture.get("skipped", [])
    summary = {
        "status": "POSTFREEZE_EVALUATION_COMPLETED",
        "prediction_freeze_sha256": sha256_file(run_root / "FINAL_PREDICTIONS_FROZEN.json"),
        "full_evaluator_report_path": str(evaluator_report),
        "full_evaluator_report_sha256": sha256_file(evaluator_report),
        "ground_truth_rows_read_by_independent_evaluator": report.get("ground_truth_rows"),
        "matched_furniture_axis_count": len(furniture.get("matched_axis_rows", [])),
        "metrics_by_ground_truth_axis": furniture.get("metrics_by_ground_truth_axis", {}),
        "metrics_all_axes": furniture.get("metrics_all_axes", {}),
        "skipped_measurement_row_count": len(skipped),
        "skipped_reasons": dict(Counter(x.get("reason", "unknown") for x in skipped)),
        "room_dimensions": report.get("room_dimensions"),
        "identity_mapping_counts": {"ground_truth_objects_mapped": report.get("identity_mapping_audit", {}).get("ground_truth_objects_mapped"),
                                     "confirmed_unique_mappings": report.get("identity_mapping_audit", {}).get("confirmed_unique_mappings"),
                                     "ambiguous_or_unmatched_mappings": report.get("identity_mapping_audit", {}).get("ambiguous_or_unmatched_mappings")},
        "cross_view_association_counts": {key: report.get("cross_view_association", {}).get(key)
                                           for key in ("status", "n_pairs", "TP", "FP", "FN", "TN", "precision", "recall", "F1")},
        "prediction_files_modified": report.get("prediction_files_modified"),
        "prediction_hashes_rechecked_after_evaluation": True,
        "room_calibration_dimensions_used_as_accuracy_evidence": False,
        "evaluation_used_for_tuning": False,
        "individual_ground_truth_rows_or_values_included": False,
    }
    write_json(run_root / "evaluation_summary.json", summary)
    run_path = run_root / "run.json"
    run_record = read_json(run_path)
    run_record["freeze_and_evaluation"] = {
        "v21_frozen_predictions_verified_read_only": True,
        "v23_prediction_freeze_created": True,
        "v23_freeze_manifest_sha256": summary["prediction_freeze_sha256"],
        "independent_evaluator_run": True,
        "independent_evaluator_report_outside_v23": str(evaluator_report),
        "independent_evaluator_report_sha256": summary["full_evaluator_report_sha256"],
        "prediction_hashes_rechecked_after_evaluation": True,
        "room_calibration_dimensions_used_as_accuracy_evidence": False,
        "evaluator_output_used_for_tuning": False,
    }
    write_json(run_path, run_record)
    matched = summary["matched_furniture_axis_count"]
    all_metrics = summary.get("metrics_all_axes", {})
    addendum = ["", "## 冻结后独立家具评测", "",
                f"V2.3 预测冻结 SHA-256：`{summary['prediction_freeze_sha256']}`。冻结后独立 evaluator 读取 {summary['ground_truth_rows_read_by_independent_evaluator']} 行评测表；仅 {matched} 个家具轴通过同物体、同轴、完整且无歧义的比较条件。",
                f"可比较轴的聚合 MAE={all_metrics.get('MAE')} m、MAPE={all_metrics.get('MAPE_percent')}%、RMSE={all_metrics.get('RMSE')} m；样本量为 {all_metrics.get('n')}，只作为低覆盖的后验诊断。",
                f"房间尺寸状态：`{summary.get('room_dimensions', {}).get('status')}`。配置房间长宽没有作为独立准确率证据。预测文件复核状态：未修改。评测结果未用于调参。",
                f"完整 evaluator 输出在 `{evaluator_report}`（该目录与 OfficeBlind_V2.3 推理/预测目录分离）。本报告只保留汇总指标，不复制逐行 GT。", ""]
    report_path = run_root / "report.md"
    with report_path.open("a", encoding="utf-8") as stream:
        stream.write("\n".join(addendum))
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--evaluator-report", type=Path, required=True)
    args = parser.parse_args()
    result = summarize(args.run_root, args.evaluator_report)
    print({"status": result["status"], "matched_axes": result["matched_furniture_axis_count"],
           "freeze_sha256": result["prediction_freeze_sha256"]})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
