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

GT SOURCE SEMANTICS (verified 2026-12-01 against official code facebookresearch/r3d,
commit at clone time; see docs/papers/06_r3d_contract_verification.md). This is the
single most important correctness fact for this dataset and MUST NOT be confused:

  * `gt_bboxes/obb_aabb` = [xmin, xmax, ymin, ymax, zmin, zmax] in the OBB LOCAL
    frame, in METRES. Dimensions = (a[1]-a[0], a[3]-a[2], a[5]-a[4]). This is the
    ADT ground-truth oriented box from which the reference answers were derived.
    VERIFIED: 226/226 `global_how_long` QA answers == max(dimensions) within 5 mm;
    226/226 `how_much_longer_dim` == |max_dim_1 - max_dim_2| within 1 cm.
  * `gt_bboxes/obb_transform` = 4x4 SE3 mapping OBB local frame -> ADT scene
    frame (Y-up). det(R)=1 in audited rows. Centre/corners are obtained by
    transforming the local AABB centre/corners (see official BBox3D).
  * `meshes/metric_scale_x|y|z` are the scale factors of the **SAM3D-reconstructed**
    meshes shipped for running the R3D methodology. They are NOT object dimensions
    and NOT ground truth. In the audited sample the three axes are IDENTICAL
    (e.g. 0.1217181533575058 on all three axes), i.e. a single isotropic rescale.
    NEVER present metric_scale_* as real object size / width / depth / height.
  * Volume GT (liters) comes from the FUNCTIONAL CAPACITY of the ADT object's
    real GLB mesh (`{instance}/3d-asset.glb` in the ADT object library), computed
    by 2 mm surface voxelization + cavity detection in the official code
    (`gt_computation_method="mesh_cavity_voxelization"`). It does NOT come from
    the SAM3D meshes in this dataset.
  * This benchmark is EVALUATION-ONLY: all rows are in split `test`; there is no
    training split (verified from dataset README and config YAML).

Level-M ONLY. Metric answers must NEVER be ranked against Level-V CV-Bench accuracy.
"""
import json
import math
from dataclasses import dataclass, asdict
from pathlib import Path

LEVEL = "M"
CONTRACT_VERSION = "r3dbench-1.1"  # 1.1: correct obb_aabb semantics; metric_scale is NOT GT
SOURCE = "facebook/r3d-bench (CC-BY-NC-4.0)"
GT_SIZE_SOURCE = "gt_bboxes.obb_aabb (ADT GT oriented box, metres)"
VOLUME_GT_SOURCE = "ADT object library GLB functional capacity (2mm voxelization)"
NOT_GT = "meshes.metric_scale_* are SAM3D reconstruction scales, NOT object size GT"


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


def bbox_dimensions(obb_aabb):
    """Return real metric dimensions (metres) from an ADT GT oriented box.

    `obb_aabb` = [xmin, xmax, ymin, ymax, zmin, zmax] in the OBB local frame
    (official BBox3D.aabb_local). Returns (dx, dy, dz), all > 0 and finite,
    or None for malformed input. This is the ONLY supported source of real
    object-size GT in this dataset. Do NOT use meshes.metric_scale_* here.
    """
    if not obb_aabb or len(obb_aabb) < 6:
        return None
    try:
        a = [float(x) for x in obb_aabb[:6]]
    except (TypeError, ValueError):
        return None
    d = (a[1] - a[0], a[3] - a[2], a[5] - a[4])
    if any((not math.isfinite(x)) or x <= 0 for x in d):
        return None
    return d


def longest_dimension(obb_aabb):
    """Real longest-edge size (metres) = max(bbox_dimensions); matches QA GT."""
    d = bbox_dimensions(obb_aabb)
    return max(d) if d else None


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
        "gt_size_source": GT_SIZE_SOURCE,
        "volume_gt_source": VOLUME_GT_SOURCE,
        "metric_scale_is_not_gt": NOT_GT,
        "evaluation_only_no_train_split": True,
        "fabricated_gt": False,
    }


def qa_dict(q):
    return asdict(q)
