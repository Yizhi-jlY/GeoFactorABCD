"""Read-only scanner for the user's local real-estate material pack.

STRICT RULES (from the user, 2026-11-30):
  * NEVER modify/overwrite/rename any source file. Read only.
  * NEVER upload business images to any third-party service or public repo.
    All derivatives are written OUTSIDE the git repos, under --out.
  * NEVER fabricate ground truth. The "识别值" column in 房源信息.md is a
    VISION MODEL PREDICTION (bucketed, with self-reported confidence), NOT a
    measured size. mm/㎡ numbers in 依据说明 are FLOORPLAN-DRAWING annotations
    (weak supervision only). "套内面积页面标称" is a LISTING CLAIM. Product
    buckets like "床≥1.2m" are CATEGORY PRIORS / product specs. There is no
    independent metric GT anywhere in this pack -> scenes are usable only for
    qualitative validation, weak supervision or application testing.

It classifies files, groups property -> room -> object, analyses image quality
with PIL/numpy, extracts floorplan dimension annotations and cross-view photo
references from the markdown, builds a unified scene manifest + data reader
contract, and renders an offline HTML board (relative image paths only).

Usage:
  python deploy/scan_realestate.py \
    --source "C:/Users/JLY/Desktop/房屋/华师大_长度面积类_特征识别素材包_20261124/房源素材" \
    --summary "C:/Users/JLY/Desktop/房屋/华师大_长度面积类_特征识别素材包_20261124/汇总表" \
    --out "C:/Users/JLY/Desktop/房屋/realestate_scan"
"""
import argparse
import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

PROVENANCE = {
    "model_prediction": "vision/js+vision 识别值 + 置信度：模型预测，非真值",
    "floorplan_dimension": "依据说明中的 mm/㎡ 图纸标注：户型图已知尺寸，仅弱监督",
    "product_spec": "床≥1.2m / 电视等档位：产品型号规格或类别先验",
    "category_prior": "分档向量/常见类别先验",
    "listing_claim": "页面标称套内面积等：第三方声明，非测量",
    "web_structured": "网页结构化字段，无视觉推理",
}

ROOM_KEYWORDS = [
    ("卫生间", "bathroom"), ("厨房", "kitchen"), ("料理台", "kitchen"),
    ("阳台", "balcony"), ("卧室", "bedroom"), ("床", "bedroom"),
    ("客厅", "living_room"), ("电视", "living_room"),
    ("书房", "study"), ("书桌", "study"), ("餐厅", "dining"),
]


def sha256(path, block=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(block), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_markdown_tables(text):
    """Return list of tables; each table is (header_cells, [row_cells, ...])."""
    tables = []
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        if lines[i].strip().startswith("|"):
            block = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                block.append(lines[i].strip())
                i += 1
            rows = [[c.strip() for c in ln.strip("|").split("|")] for ln in block]
            rows = [r for r in rows if not all(re.fullmatch(r":?-{2,}:?", c) for c in r)]
            if len(rows) >= 2:
                tables.append((rows[0], rows[1:]))
        else:
            i += 1
    return tables


def parse_info_md(path):
    text = path.read_text(encoding="utf8", errors="replace")
    basic, features, raw_note = {}, [], ""
    for header, rows in parse_markdown_tables(text):
        hset = set(header)
        if {"项目", "内容"} <= hset:
            for r in rows:
                if len(r) >= 2:
                    basic[r[0]] = r[1]
        if "识别值" in hset and "特征" in hset:
            idx = {name: j for j, name in enumerate(header)}
            for r in rows:
                def g(name):
                    j = idx.get(name)
                    return r[j] if j is not None and j < len(r) else ""
                features.append({
                    "feature": g("特征"), "recognized_value": g("识别值"),
                    "vector": g("向量"), "confidence": g("置信度"),
                    "method": g("识别方式"), "status": g("识别状态"),
                    "basis": g("依据说明"),
                })
    m = re.search(r"(本房源目标特征均来自网页结构化数据[^\n]*)", text)
    if m:
        raw_note = m.group(1)
    return {"basic": basic, "features": features, "web_structured_note": raw_note}


def extract_photo_refs(basis):
    nums = set()
    for n in re.findall(r"照片\s*(\d+)", basis or ""):
        try:
            nums.add(int(n))
        except ValueError:
            pass
    return sorted(nums)


def extract_dimension_annotations(basis):
    out = []
    for m in re.finditer(r"(\d{3,5})\s*mm", basis or ""):
        out.append({"value": int(m.group(1)), "unit": "mm", "kind": "floorplan_dimension",
                    "context": basis[max(0, m.start() - 24):m.end() + 24].strip()})
    for m in re.finditer(r"(\d+(?:\.\d+)?)\s*㎡", basis or ""):
        out.append({"value": float(m.group(1)), "unit": "m2", "kind": "floorplan_area",
                    "context": basis[max(0, m.start() - 24):m.end() + 24].strip()})
    return out


def infer_room(feature, basis):
    text = (feature or "") + " " + (basis or "")
    for kw, room in ROOM_KEYWORDS:
        if kw in text:
            return room
    return "unspecified"


def classify_provenance(method, status, feature):
    if status == "not_photographed":
        return "not_observable"
    if method in ("vision", "js+vision"):
        return "model_prediction"
    if "结构化" in (feature or "") or "web" in (status or "").lower():
        return "web_structured"
    if any(k in (feature or "") for k in ("床", "电视", "沙发", "空调")):
        return "product_spec"
    return "model_prediction"


def image_quality(path):
    """PIL/numpy heuristics. Flags are WEAK hints, never ground truth."""
    with Image.open(path) as im:
        w, h = im.size
        mode = im.mode
        gray = np.asarray(im.convert("L").resize((min(w, 512), min(h, 512))),
                          dtype=np.float64)
    # Laplacian variance (blur proxy) via 4-neighbour kernel, pure numpy.
    lap = (4 * gray[1:-1, 1:-1] - gray[:-2, 1:-1] - gray[2:, 1:-1]
           - gray[1:-1, :-2] - gray[1:-1, 2:])
    blur = float(lap.var())
    bright = float(gray.mean())
    contrast = float(gray.std())
    gx = np.abs(np.diff(gray, axis=1)).mean() if gray.shape[1] > 1 else 0.0
    flags = []
    if blur < 50:
        flags.append("possible_blur")
    if bright < 45:
        flags.append("low_light")
    if bright > 225:
        flags.append("overexposed")
    if contrast < 18:
        flags.append("low_contrast")
    aspect = w / max(h, 1)
    if aspect < 0.55 or aspect > 2.6:
        flags.append("extreme_aspect")
    return {"width": w, "height": h, "mode": mode, "aspect": round(aspect, 3),
            "laplacian_var": round(blur, 1), "brightness": round(bright, 1),
            "contrast": round(contrast, 1), "edge_mean": round(float(gx), 2),
            "weak_flags": flags}


def normalise_feature_name(name):
    return re.sub(r"\s+", "", name or "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--summary", default="")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    source = Path(args.source)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).isoformat()

    scenes = []
    all_images = 0
    for prop in sorted(p for p in source.iterdir() if p.is_dir()):
        md = prop / "房源信息.md"
        if not md.exists():
            continue
        info = parse_info_md(md)
        basic = info["basic"]
        pid = basic.get("房源ID") or prop.name
        img_dir = prop / "实拍图"
        images = []
        if img_dir.is_dir():
            for jp in sorted(img_dir.glob("*"), key=lambda p: (not p.name[:-4].lstrip("-").isdigit(), p.name)):
                if jp.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp"):
                    continue
                try:
                    q = image_quality(jp)
                except Exception as e:
                    q = {"error": f"{type(e).__name__}: {e}"}
                images.append({
                    "file": jp.name,
                    "rel_path": str(jp.relative_to(out.parent)).replace("\\", "/"),
                    "bytes": jp.stat().st_size,
                    "sha256": sha256(jp)[:16],
                    "quality": q,
                })
        all_images += len(images)

        features = []
        for f in info["features"]:
            refs = extract_photo_refs(f["basis"])
            dims = extract_dimension_annotations(f["basis"])
            prov = classify_provenance(f["method"], f["status"], f["feature"])
            features.append({
                "name": normalise_feature_name(f["feature"]),
                "recognized_value": f["recognized_value"],  # bucket, NOT metric GT
                "vector": f["vector"], "confidence": f["confidence"],
                "method": f["method"], "status": f["status"],
                "provenance": prov, "provenance_note": PROVENANCE.get(prov, ""),
                "room": infer_room(f["feature"], f["basis"]),
                "basis": f["basis"],
                "photo_refs_1based": refs,
                "photo_paths": [images[r - 1]["rel_path"] for r in refs
                                if 1 <= r <= len(images)],
                "dimension_annotations": dims,
                "has_metric_gt": False,
            })

        rooms = {}
        for ft in features:
            rooms.setdefault(ft["room"], []).append(ft["name"])
        scenes.append({
            "property_id": pid,
            "property_dir": prop.name,
            "title": basic.get("小区") or prop.name.split("_")[0],
            "basic": basic,
            "web_structured_note": info["web_structured_note"],
            "n_images": len(images),
            "images": images,
            "rooms": rooms,
            "features": features,
            "n_dimension_annotations": sum(len(f["dimension_annotations"]) for f in features),
            "gt_policy": "NO_INDEPENDENT_METRIC_GT: qualitative/weak-supervision only",
        })

    # xlsx provenance: list only, never copied into repo.
    summary_files = []
    if args.summary and Path(args.summary).is_dir():
        for x in sorted(Path(args.summary).glob("*.xlsx")):
            summary_files.append({"file": x.name, "bytes": x.stat().st_size,
                                  "sha256": sha256(x)[:16],
                                  "role": "listing-level summary table (read-only)"})

    manifest = {
        "generated_at_utc": stamp,
        "contract_version": "housing-manifest-1.0",
        "source_dir": str(source),
        "read_only": True,
        "business_images_uploaded": False,
        "outside_git_repo": True,
        "provenance_legend": PROVENANCE,
        "level": "M-adjacent (no metric GT) / qualitative + weak supervision / application test",
        "n_properties": len(scenes),
        "n_images": all_images,
        "n_features": sum(len(s["features"]) for s in scenes),
        "n_dimension_annotations": sum(s["n_dimension_annotations"] for s in scenes),
        "summary_files": summary_files,
        "fabricated_gt": False,
        "scenes": scenes,
    }
    (out / "scene_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf8")

    # Data-reader contract.
    reader = """# 房源数据读取接口（housing-manifest-1.0）

- `scene_manifest.json` 是唯一入口。只读扫描，源文件未被修改，业务图片未上传。
- 每个 scene 的 `features[].recognized_value` 是 **vision 模型预测分档**，
  `confidence` 是模型自报置信度；**均不是尺寸真值**。
- `features[].dimension_annotations` 来自依据说明里的 mm/㎡ 图纸标注，
  属 `floorplan_dimension/area`，只能作弱监督。
- `basic['套内面积(页面标称)']` 是页面声明 `listing_claim`。
- `features[].provenance` 取值见 manifest 的 `provenance_legend`。
- `features[].photo_paths` 为 1-based “照片N” 引用对应的相对图片路径。
- `images[].quality.weak_flags` 为 PIL/numpy 弱提示（模糊/低光/畸变），
  不是人工标注，不可当真值。
- `has_metric_gt` 恒为 False：本资料包无独立尺寸真值，禁止虚构 GT。
- 用途：定性验证、弱监督、应用测试；不得进入 Level-M 定量 MAPE 主表。
"""
    (out / "DATA_READER.md").write_text(reader, encoding="utf8")

    # Minimal human-annotation list: highest-value items only.
    priority = []
    for s in scenes:
        cand = [f for f in s["features"]
                if f["dimension_annotations"] and len(f["photo_paths"]) >= 2]
        for f in cand[:2]:
            priority.append({
                "property_id": s["property_id"], "title": s["title"],
                "feature": f["name"], "model_prediction": f["recognized_value"],
                "floorplan_hint_m": [d["value"] for d in f["dimension_annotations"]
                                     if d["unit"] == "mm"][:3],
                "cross_view_photos": f["photo_paths"][:4],
                "ask": "请用卷尺/已知参照物给出该家具真实尺寸(米)，并确认这些照片是否同一物体",
            })
    (out / "MIN_HUMAN_ANNOTATION.json").write_text(
        json.dumps({"n": len(priority), "items": priority,
                    "note": "最小标注：只索取对算法验证最有价值的家具尺寸与跨视角对应，"
                            "不要求人工标注全部房源"}, indent=2, ensure_ascii=False),
        encoding="utf8")

    # Offline HTML board (relative paths, no upload).
    def esc(x):
        return str(x).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

    cards = []
    for s in scenes[:12]:  # first 12 properties to keep the board light
        # rel_path is relative to out.parent (房屋/); board.html sits in out/,
        # so prefix ../ for the browser to resolve the local image.
        def href(p):
            return "../" + str(p)
        imgs = "".join(
            f'<a href="{esc(href(i["rel_path"]))}" target="_blank">'
            f'<img src="{esc(href(i["rel_path"]))}" loading="lazy" '
            f'onerror="this.style.display=\'none\'"></a>'
            for i in s["images"][:8])
        feats = "".join(
            f'<li><b>{esc(f["name"])}</b>: {esc(f["recognized_value"])} '
            f'[{esc(f["provenance"])}] conf={esc(f["confidence"])} '
            f'room={esc(f["room"])}</li>' for f in s["features"][:6])
        cards.append(f'<div class="card"><h3>{esc(s["title"])} · {esc(s["property_id"])}</h3>'
                     f'<div class="imgs">{imgs}</div><ul>{feats}</ul></div>')
    html = f"""<!doctype html><meta charset="utf-8"><title>房源资料对应看板（只读）</title>
<style>
body{{font-family:system-ui;background:#f7f8fa;color:#1f2329;margin:0;padding:18px}}
h1{{font-size:20px}} .card{{background:#fff;border:1px solid #e3e6eb;border-radius:10px;
padding:12px;margin:12px 0;box-shadow:0 1px 3px #0001}}
.imgs img{{width:120px;height:90px;object-fit:cover;margin:3px;border-radius:5px;border:1px solid #ddd}}
li{{font-size:13px;margin:3px 0}}
.note{{background:#fff7e6;border:1px solid #ffd591;padding:10px;border-radius:8px;font-size:13px}}
</style><h1>房源原图 ↔ 户型/目标特征对应看板（只读本地生成）</h1>
<div class="note">识别值=<b>模型预测</b>非真值；mm/㎡ 标注=户型图弱监督；套内面积=页面标称。
无独立尺寸 GT，禁止虚构。共 {len(scenes)} 套 / {all_images} 图，展示前 12 套。</div>
{''.join(cards)}"""
    (out / "board.html").write_text(html, encoding="utf8")

    print(json.dumps({
        "n_properties": len(scenes), "n_images": all_images,
        "n_features": manifest["n_features"],
        "n_dimension_annotations": manifest["n_dimension_annotations"],
        "n_priority_annotations": len(priority),
        "out": str(out), "board": str(out / "board.html"),
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    sys.exit(main())
