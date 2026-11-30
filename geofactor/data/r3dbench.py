"""R3D-Bench (facebook/r3d-bench, CC-BY-NC-4.0) data contract (Level M).

R3D-Bench provides REAL metric ground truth: 2,950 questions / 57 sequences,
15 types, with answers in meters (677), liters (164) or categorical/bool.
Eval metrics: percentage_error (2036 numeric) and accuracy (914 categorical).

IMPORTANT DATA DEPENDENCY (verified 2026-11-30 by auditing the downloaded
parquet): the HF dataset ships QA annotations, GT 3D boxes, meshes and
segmentations, but **NO RGB frames**. Frames come from Aria Digital Twin (ADT),
which requires a separate download / terms. Therefore:
  * GT-size analysis and mesh-based geometry experiments CAN run now (no RGB).
  * Full R3D VLM/tool reasoning on images is BLOCKED until ADT frames are obtained.
The loader never fabricates frames or answers.

Level-M ONLY. Metric answers must NEVER be ranked against Level-V CV-Bench accuracy.
"""
import json
from dataclasses import dataclass, asdict
from pathlib import Path

LEVEL = "M"
CONTRACT_VERSION = "r3dbench-1.0"
SOURCE = "facebook/r3d-bench (CC-BY-NC-4.0)"


@dataclass
class QA:
    annotation_id: str
    sequence_id: str
    question_type: str
    question_text: str
    gt_answer: str
    gt_answer_type: str
    eval_mode: str
    eval_metric: str
    gt_answer_unit: object
    gt_computation_method: object
    referenced_objects: list
    timestamp_ns_start: int
    timestamp_ns_end: int


def load_qa(root):
    """Load QA annotations from the downloaded parquet (pyarrow required)."""
    import pyarrow.parquet as pq
    p = Path(root) / "data" / "qa_annotations" / "qa_annotations.parquet"
    if not p.is_file():
        raise FileNotFoundError(f"R3D-Bench QA parquet missing: {p}")
    rows = pq.read_table(p).to_pylist()
    out = []
    for d in rows:
        out.append(QA(
            annotation_id=str(d["annotation_id"]), sequence_id=str(d["sequence_id"]),
            question_type=str(d["question_type"]), question_text=str(d["question_text"]),
            gt_answer=str(d["gt_answer"]), gt_answer_type=str(d["gt_answer_type"]),
            eval_mode=str(d["eval_mode"]), eval_metric=str(d["eval_metric"]),
            gt_answer_unit=d.get("gt_answer_unit"),
            gt_computation_method=d.get("gt_computation_method"),
            referenced_objects=list(d.get("referenced_objects") or []),
            timestamp_ns_start=int(d["timestamp_ns_start"]),
            timestamp_ns_end=int(d["timestamp_ns_end"]),
        ))
    return out


def numeric_gt(qa):
    """Return float GT in metres/liters for percentage_error questions, else None."""
    if qa.gt_answer_type != "float":
        return None
    try:
        return float(qa.gt_answer)
    except (TypeError, ValueError):
        return None


def percentage_error(pred, qa):
    """R3D's percentage_error = |pred-gt|/|gt| (lower is better)."""
    gt = numeric_gt(qa)
    if gt is None or gt == 0 or pred is None:
        return None
    return abs(float(pred) - gt) / abs(gt)


def audit(qas):
    """Dataset audit dict. No GT fabrication; reports source and frame dependency."""
    import collections
    types = collections.Counter(q.question_type for q in qas)
    metrics = collections.Counter(q.eval_metric for q in qas)
    units = collections.Counter(str(q.gt_answer_unit) for q in qas)
    seqs = len(set(q.sequence_id for q in qas))
    return {
        "contract_version": CONTRACT_VERSION,
        "level": LEVEL,
        "source": SOURCE,
        "n_questions": len(qas),
        "n_sequences": seqs,
        "n_types": len(types),
        "by_type": dict(sorted(types.items())),
        "by_eval_metric": dict(metrics),
        "by_answer_unit": dict(units),
        "has_rgb_frames": False,
        "rgb_frame_dependency": "Aria Digital Twin (separate download/terms); VLM tool reasoning BLOCKED without it",
        "gt_size_analysis_available": True,
        "has_metric_size_gt_m": True,
        "gt_is_real": True,
        "fabricated_gt": False,
    }


def qa_dict(q):
    return asdict(q)
