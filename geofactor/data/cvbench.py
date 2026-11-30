"""CV-Bench unified evaluation contract (Level V).

Level M = metric 3D reconstruction (A/B/C/D main table, MAPE in metres).
Level V = VLM multiple-choice spatial reasoning (accuracy).

CV-Bench is a Level-V benchmark ONLY. It provides no absolute size in metres,
no camera pose, no depth map and no instance mask. Its ``target_size`` field is
a PIXEL target area on 805/2638 records (e.g. 283.0) and ``null`` elsewhere;
it is NOT a metric size. There is therefore no metric ground truth on any record,
and CV-Bench CANNOT replace ARKitScenes / 3D-FRONT for the Level-M main table.
Its accuracy must never be ranked against MAPE.

This module is the single authoritative loader/answer-extraction/scoring entry
for Level V. All VLM baselines share: the same fixed stratified subset, the same
prompt suffix, the same answer extraction and the same accuracy implementation.
"""
import json
import re
from dataclasses import dataclass, asdict
from pathlib import Path

LEVEL = "V"
CONTRACT_VERSION = "cvbench-1.0"
ANSWER_PROMPT_SUFFIX = (
    "\nReply with JSON only, exactly: {\"answer\": \"<letter>\"}. "
    "Use one of the choice letters shown above. No explanation."
)


@dataclass
class Item:
    uid: str
    split: str                 # "2D" | "3D"
    task: str                  # Count | Relation | Depth | Distance ...
    question: str
    choices: list
    answer_letter: str         # "A".."F"
    answer_text: str
    prompt: str
    image_rel: str
    source: str
    source_dataset: str
    bbox: object
    target_size_px: object = None   # pixel target area on 805/2638 records, NOT metres
    has_metric_size_gt_m: bool = False   # always False: no metric size/pose/depth anywhere
    level: str = LEVEL


def _letter(answer, choices):
    m = re.search(r"\(([A-Za-z])\)", str(answer))
    if not m:
        raise ValueError(f"unparsable gold answer: {answer!r}")
    letter = m.group(1).upper()
    if ord(letter) - 65 >= len(choices):
        raise ValueError(f"gold letter {letter} outside {len(choices)} choices")
    return letter


def load_items(root, splits=("2D", "3D")):
    """Load the annotation JSONL. Image files are checked separately (see image_path)."""
    root = Path(root)
    files = {"2D": root / "test_2d.jsonl", "3D": root / "test_3d.jsonl"}
    items = []
    for s in splits:
        path = files[s]
        if not path.is_file():
            raise FileNotFoundError(f"CV-Bench annotation missing: {path}")
        for line in path.read_text(encoding="utf8").splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            letter = _letter(d["answer"], d["choices"])
            items.append(Item(
                uid=f"{s}:{d['filename']}",
                split=str(d.get("type", s)),
                task=str(d["task"]),
                question=str(d["question"]),
                choices=list(d["choices"]),
                answer_letter=letter,
                answer_text=str(d["choices"][ord(letter) - 65]),
                prompt=str(d["prompt"]),
                image_rel=str(d["filename"]).replace("\\/", "/"),
                source=str(d.get("source", "")),
                source_dataset=str(d.get("source_dataset", "")),
                bbox=d.get("bbox"),
                target_size_px=d.get("target_size"),
                has_metric_size_gt_m=False,
            ))
    return items


def stratified_subset(items, per_task, seed=42):
    """Deterministic, balanced subset: the SAME items for every baseline."""
    import random
    groups = {}
    for i, it in enumerate(items):
        groups.setdefault((it.split, it.task), []).append((i, it))
    rng = random.Random(seed)
    picked = []
    for key in sorted(groups):
        rows = sorted(groups[key], key=lambda t: t[1].uid)
        rng.shuffle(rows)
        picked.extend(rows[:per_task])
    return sorted(picked, key=lambda t: t[0])


def image_path(root, item):
    """Resolve the image; raise with an explicit reason when the dataset is incomplete.

    CV-Bench ships images inside ``test_*.parquet``. Either the parquet has been
    rebuilt into ``img/`` by ``build_img.py``, or the parquet itself must be present.
    A missing image is a hard BLOCKER, never a silently skipped sample.
    """
    root = Path(root)
    p = root / item.image_rel
    if p.is_file():
        return p
    parquet = root / ("test_2d.parquet" if item.split == "2D" else "test_3d.parquet")
    if parquet.is_file():
        raise FileNotFoundError(
            f"image {item.image_rel} not extracted; run build_img.py on {parquet}")
    raise FileNotFoundError(
        f"image {item.image_rel} missing AND {parquet.name} not downloaded "
        "(dataset is annotations-only; Level-V evaluation is BLOCKED)")


def parse_model_answer(response, n_choices):
    """Single authoritative answer extraction, shared by all VLM baselines."""
    if isinstance(response, dict):
        raw = response.get("answer", "")
    else:
        raw = str(response)
    m = re.search(r"\b([A-Fa-f])\b", str(raw))
    if m:
        letter = m.group(1).upper()
        if ord(letter) - 65 < n_choices:
            return letter
    m = re.search(r"\(([A-Fa-f])\)", str(raw))
    if m and ord(m.group(1).upper()) - 65 < n_choices:
        return m.group(1).upper()
    return None


def score(records):
    """Accuracy overall and per (split, task). Unparsable answers count as wrong."""
    def acc(rows):
        return (sum(1 for r in rows if r["correct"]) / len(rows)) if rows else None
    groups = {}
    for r in records:
        groups.setdefault((r["split"], r["task"]), []).append(r)
    return {
        "n": len(records),
        "n_parsed": sum(1 for r in records if r["pred_letter"] is not None),
        "accuracy": acc(records),
        "random_baseline": (sum(1.0 / len(r["choices"]) for r in records) / len(records)
                            if records else None),
        "by_task": {f"{k[0]}/{k[1]}": {"n": len(v), "accuracy": acc(v)}
                    for k, v in sorted(groups.items())},
        "level": LEVEL,
        "contract_version": CONTRACT_VERSION,
        "has_metric_size_gt_m": False,
        "target_size_is_pixel_area": True,
    }


def item_dict(it):
    return asdict(it)
