"""MindCube (MLL-Lab/MindCube, MIT) data contract (Level V).

MindCube evaluates spatial mental modeling from limited views: 21,154 questions
over 3,268 images; cognitive mapping, perspective-taking, mental simulation.
Every question is multiple-choice (A/B/C/D) over a small set of viewpoints.

LEVEL = V (VQA accuracy). MUST NOT be ranked against Level-M MAPE (metres).

Contract version mindcube-1.0 fixes:
  * split: 'tinybench' (1050), 'test' (full, 21154), 'train' (10000).
  * prompt suffix and answer parsing (parse_model_answer) -- same discipline as
    cvbench-1.0 so every VLM baseline goes through one entry point.
  * has_metric_size_gt_m = False: no metre GT; images are rendered synthetic
    scenes with object labels, not physical measurements.

Images are inside data.zip under other_all_image/<task>/<group>/<view>_<angle>.png.
The loader only reads jsonl metadata and resolves image paths; it never fabricates
answers and never mixes this benchmark into the Level-M leaderboard.
"""
import json
import random
import re
from dataclasses import dataclass, asdict
from pathlib import Path

LEVEL = "V"
CONTRACT_VERSION = "mindcube-1.0"
SOURCE = "MLL-Lab/MindCube (MIT)"
SPLITS = {"tinybench": "MindCube_tinybench.jsonl",
          "test": "MindCube.jsonl",
          "train": "MindCube_train.jsonl"}
PROMPT_SUFFIX = ("Answer with exactly one option letter (A/B/C/D) and nothing else. "
                 "You may use the multiple views to reason about 3D space.")


@dataclass
class Item:
    uid: str
    category: list
    qtype: str
    question: str
    images: list
    gt_answer: str
    choices: list


def _choices_from_question(q):
    """Extract option letters and texts from a '... A. x B. y ...' question."""
    # match option markers like 'A. ' 'B. ' at token boundaries
    parts = re.split(r"(?:^|\s)([A-F])\.\s*", q)
    # parts = [prefix, letter, text, letter, text, ...]
    choices = []
    for i in range(1, len(parts) - 1, 2):
        letter = parts[i]
        text = parts[i + 1].strip()
        # strip trailing whitespace / next question text is already split
        choices.append((letter, text))
    return choices


def load_items(raw_dir, split="tinybench", limit=None, seed=42):
    """Load items from the extracted data/raw/*.jsonl (pyarrow not needed)."""
    p = Path(raw_dir) / SPLITS[split]
    if not p.is_file():
        raise FileNotFoundError(f"MindCube split file missing: {p}")
    items = []
    with p.open(encoding="utf8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            q = str(d["question"])
            items.append(Item(
                uid=str(d["id"]),
                category=list(d.get("category") or []),
                qtype=str(d.get("type") or ""),
                question=q,
                images=list(d.get("images") or []),
                gt_answer=str(d["gt_answer"]).strip().upper(),
                choices=_choices_from_question(q),
            ))
    if limit is not None and limit < len(items):
        rng = random.Random(seed)
        items = rng.sample(items, limit)
    return items


def stratified_subset(items, per_task, seed=42):
    """Fixed per-category stratified subset; shared by all baselines."""
    by_cat = {}
    for it in items:
        key = it.category[0] if it.category else "unknown"
        by_cat.setdefault(key, []).append(it)
    rng = random.Random(seed)
    out = []
    for key in sorted(by_cat):
        pool = by_cat[key]
        rng.shuffle(pool)
        out.extend(pool[:per_task])
    return out


def parse_model_answer(text):
    """Parse a single option letter; None if unparseable (counted as wrong)."""
    if text is None:
        return None
    s = str(text).strip().upper()
    m = re.search(r"\b([A-F])\b", s)
    return m.group(1) if m else None


def score(predictions):
    """predictions: list of (Item, parsed_letter_or_None). Returns dict."""
    n = len(predictions)
    parsed = sum(1 for _, p in predictions if p is not None)
    correct = sum(1 for it, p in predictions if p is not None and p == it.gt_answer)
    return {
        "level": LEVEL,
        "contract_version": CONTRACT_VERSION,
        "has_metric_size_gt_m": False,
        "n": n,
        "n_parsed": parsed,
        "accuracy": (correct / n) if n else 0.0,
        "random_baseline": 0.25,  # 4 options A-D
    }


def audit(items):
    import collections
    cats = collections.Counter(it.category[0] if it.category else "unknown" for it in items)
    types = collections.Counter(it.qtype for it in items)
    n_img = sum(len(it.images) for it in items)
    return {
        "contract_version": CONTRACT_VERSION,
        "level": LEVEL,
        "source": SOURCE,
        "n_questions": len(items),
        "n_images_total": n_img,
        "by_category": dict(sorted(cats.items())),
        "by_type": dict(sorted(types.items())),
        "has_metric_size_gt_m": False,
        "gt_is_real": "synthetic rendered scenes; no physical measurement GT",
        "fabricated_gt": False,
    }


def item_dict(it):
    return asdict(it)
