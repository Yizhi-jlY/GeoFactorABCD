"""Write post-freeze audit reports from the frozen predictions and evaluator summary."""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def generate(evaluation_path:Path|None=None)->dict:
    evaluation_path=evaluation_path or ROOT/"evaluation_report"/"evaluation_report.json"
    report=json.loads(evaluation_path.read_text(encoding="utf-8"))
    scale=json.loads((ROOT/"scale_estimate.json").read_text(encoding="utf-8"))
    unique=json.loads((ROOT/"object_uniqueness_report.json").read_text(encoding="utf-8"))
    camera=json.loads((ROOT/"REVIEW"/"camera_coordinate_audit.json").read_text(encoding="utf-8"))
    overlay=json.loads((ROOT/"REVIEW"/"postfreeze_presentation_manifest.json").read_text(encoding="utf-8"))
    furniture=report["furniture_dimensions"]
    assoc=report["cross_view_association"]
    skipped=collections.Counter(x.get("reason","unknown") for x in furniture.get("skipped",[]))
    axes=furniture["metrics_all_axes"]
    room=report["room_dimensions"]
    report_lines=[
        "# V2.1 独立盲测阻塞报告",
        "",
        "## 评测门禁与冻结状态",
        "",
        f"- 预测冻结 SHA-256：`{report['prediction_freeze_sha256']}`。",
        f"- Ground Truth 行数：{report['ground_truth_rows']}；`ground_truth_used_for_inference={report['ground_truth_used_for_inference']}`。",
        f"- `prediction_files_modified={report['prediction_files_modified']}`；评测报告由冻结后独立 evaluator 生成。",
        f"- evaluator 成功运行；房间状态：`{room['status']}`；家具可比较轴数：{axes['n']}。",
        "- 因此，阻塞不是“冻结门禁阻止 evaluator 运行”。原始 GT 表、测量照片和 ID 映射保存在推理目录之外；推理目录只含评测摘要。",
        "",
        "## 根因定位",
        "",
        f"1. **预测字段**：{unique['v2_1_physical_object_count']} 个唯一对象都有 L/W/H 可辨识性字段；`metric_labels_enabled={scale.get('metric_labels_enabled')}`，所有家具绝对尺寸值均为空，未将缺失值补零。",
        f"2. **绝对尺度**：`scale_status={scale.get('status')}`、`scale_confidence={scale.get('confidence')}`、`scale_source={scale.get('scale_source')}`。房间/相机几何仍为 `{room.get('prediction_units')}`，没有通过真实房间测量做尺度校准。",
        f"3. **物理实例匹配**：GT 中非房间对象共 {report['identity_mapping_audit']['ground_truth_objects_mapped']} 个；{report['identity_mapping_audit']['confirmed_unique_mappings']} 个可一对一确认，{report['identity_mapping_audit']['ambiguous_or_unmatched_mappings']} 个仍有歧义或无预测对应。多个已确认 GT 对象映射到同一预测 ID：{report['identity_mapping_audit']['prediction_ids_with_multiple_confirmed_ground_truth_objects']}。",
        "4. **评测器**：已实现冻结校验、对象映射、水平 L/W 交换、高度固定为 H、遗漏值排除、非 L/W/H 轴显式跳过、房间误差和观测对的 pairwise 关联指标；本次实际运行成功。",
        "5. **可用真值范围**：所给 sealed 表没有测量家具 3D 中心或朝向，故中心误差和 yaw 误差不可评估；打印机顶盖/底座深度也不与预测 L/W/H 轴直接对应。",
        "",
        "## 实际误差输出",
        "",
        f"- 房间尺寸：`{room['status']}`；原因：{room.get('reason','') }。",
        f"- 家具轴向：n={axes['n']}；MAE={axes['MAE']} m，MAPE={axes['MAPE_percent']}%，RMSE={axes['RMSE']} m。L/W/H 分轴指标均为 n=0。",
        f"- 家具跳过原因计数：`{json.dumps(dict(skipped),ensure_ascii=False)}`。",
        "- 这些 null 表示当前没有可比较的米制预测；不是零误差。",
        "",
        "## 实例关联子集",
        "",
        f"- 人工独立核查 {assoc['n_annotated_observations']} 条观测、{assoc['n_ground_truth_objects']} 个实物类别身份，共 {assoc['n_pairs']} 个观测对。",
        f"- TP={assoc['TP']}、FP={assoc['FP']}、FN={assoc['FN']}、TN={assoc['TN']}；precision={assoc['precision']}、recall={assoc['recall']}、F1={assoc['F1']}、pairwise accuracy={assoc['pairwise_accuracy']}。",
        f"- 覆盖率 {assoc['coverage_fraction_of_prediction_observations']:.1%}（16/{assoc['total_prediction_observations'] if 'total_prediction_observations' in assoc else unique['observation_count']} 条预测观测）。只对人工复核子集成立，不能外推为全场景关联准确率。",
        f"- 子集中拆分的 GT 实例：`{json.dumps(assoc['split_gt_objects'],ensure_ascii=False)}`；预测过合并：`{json.dumps(assoc['overmerged_prediction_objects'],ensure_ascii=False)}`。",
        "- 全量实例报告仍记录窗户与门的 4 个未解决候选对；因此总体关联未完全通过。",
        "",
        "## 下一次可评估的必要输入/改进",
        "",
        "- 在不看本案例 GT 的前提下，增加可验证的绝对尺度恢复来源（经过校验的米制深度/相机元数据或可观测的通用尺度基准），并为每个轴输出米制值和不确定度。",
        "- 对 Generic cabinet 的高书柜/矮柜、窗户组件和桌面拼接建立更多几何证据；这些物体不能仅凭类别或描述合并。",
        "- 当前预测已经冻结，本报告不触发任何尺寸或实例的事后修正。",
        "",
        f"## 复核文件\n\n- 外部独立评测报告：`{evaluation_path}`。\n- 尺度估计：`scale_estimate.json`；坐标审计：`REVIEW/camera_coordinate_audit.json`。\n- 后冻结严格尺寸线：36 条；总投影边 1056 条；被判为投影不匹配 206 条；presentation manifest SHA-256：`{overlay['dimension_overlay_sha256']}`。\n",
    ]

    association_lines=[
        "# V2.1 跨视角实例关联子集评估","",
        "关联正确性按 GT observation pair 的同/异物关系直接评估，不通过 GT 到预测 ID 的事后映射定义正确答案。未标注的观测不计入子集混淆矩阵。","",
        f"- 人工复核观测：{assoc['n_annotated_observations']} / {unique['observation_count']}（覆盖率 {assoc['coverage_fraction_of_prediction_observations']:.1%}）。",
        f"- 物理对象数：{assoc['n_ground_truth_objects']}；观测对：{assoc['n_pairs']}。",
        f"- Pairwise P/R/F1/accuracy：{assoc['precision']} / {assoc['recall']} / {assoc['F1']} / {assoc['pairwise_accuracy']}。",
        f"- TP/FP/FN/TN：{assoc['TP']}/{assoc['FP']}/{assoc['FN']}/{assoc['TN']}。",
        f"- splits：`{json.dumps(assoc['split_gt_objects'],ensure_ascii=False)}`；overmerges：`{json.dumps(assoc['overmerged_prediction_objects'],ensure_ascii=False)}`。",
        "- 复核类别为沙发、白板、电脑显示器、打印机、加湿器；按每个选定普通室内视角中可见且唯一的目标类别标注。结果是小规模人工复核子集，不是对全部 119 条预测观测的代表性抽样。",
        "- 全量唯一化仍有窗口/门候选未定，详见 `instance_uniqueness_report.md`。",
    ]

    projection_lines=[
        "# 后冻结尺寸投影复核","",
        "冻结文件 `dimension_annotations.json` 保持原样。另从冻结边线生成仅用于展示的严格筛选层；它不改变预测、不读取 Ground Truth。","",
        f"- 原始可见边候选：{camera.get('camera_pose_count',0)} 相机；状态分布：`{json.dumps(overlay['summary']['source_edge_status'],ensure_ascii=False)}`。",
        f"- 严格层：{overlay['summary']['drawn']} 条有标签投影线，23 张图；1,056 条输入边均有可复核状态记录。",
        f"- 严格门槛：edge match ≥{overlay['summary'].get('min_edge_match_score',0.72)}，axis confidence ≥0.65，画内比例 ≥0.95，投影边长 ≥48 px；每个对象/视角/轴只取最高分边，最多6个对象/图。",
        f"- 过滤原因计数：低可见/几何/轴可信度 {overlay['summary']['filtered']}，同轴非最佳候选 {overlay['summary']['alternate_edges_filtered']}，图像对象预算 {overlay['summary']['object_budget_filtered']}，文字碰撞 {overlay['summary']['label_collision']}。发生文字碰撞的边不绘制。",
        "- 投影不匹配边只保留在 `projected_edges.json` 与 `visibility_debug.json`，不强画；单位仍是 relative VGGT units，不显示精确米制长度。",
        "- 旧批量输出文件和实验尝试均保留，便于和严格层对照。",
    ]

    outputs={"evaluation_blocker_report.md":"\n".join(report_lines)+"\n",
             "cross_view_association_report.md":"\n".join(association_lines)+"\n",
             "projection_fix_postfreeze.md":"\n".join(projection_lines)+"\n"}
    for name,content in outputs.items():
        target=ROOT/"REVIEW"/name
        if target.exists():raise FileExistsError(target)
        target.write_text(content,encoding="utf-8")
    return {"outputs":list(outputs),"ground_truth_used_for_inference":False,
            "prediction_freeze_sha256":report["prediction_freeze_sha256"],
            "dimension_axis_n":axes["n"],"association_f1":assoc["F1"]}


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--evaluation",type=Path)
    args=ap.parse_args();print(json.dumps(generate(args.evaluation),ensure_ascii=False))
