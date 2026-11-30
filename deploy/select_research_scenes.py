"""Select 5-10 best real-estate scenes for method development (read-only).

Scores each of the 71 housing scenes from scene_manifest.json on the six
capabilities the user asked about:
  1. floorplan          户型图 present (basis mentions 户型图 / mm annotation)
  2. scale_ref          尺度参照 (mm or m2 floorplan_dimension/area annotation)
  3. multi_view         多视角观测 (# images, cross-view photo refs)
  4. matchable_furniture 可匹配家具 (features naming concrete furniture/room)
  5. dim_annotations    已有尺寸标注 (# real annotations, mm preferred over m2)
  6. independent_gt     可作为独立评测真值 (NONE here: has_metric_gt=False)

CRITICAL: this dataset has NO independent metric GT (fabricated_gt=False,
has_metric_gt=False). Dimension annotations are floorplan weak supervision only.
The whole set is Level-M-adjacent / weak-supervision / application test and must
NOT enter the Level-M MAPE leaderboard. Selection is for QUALITATIVE method
development + minimal human measurement, not paper-grade quantitative results.

Read-only: never modifies source images, never uploads. Output goes to
realestate_scan/ (outside git repos).

Usage:
  python deploy/select_research_scenes.py \
      --manifest ../realestate_scan/scene_manifest.json \
      --out-dir ../realestate_scan
"""
import argparse
import json
import re
from pathlib import Path

FURNITURE_WORDS = ["床", "桌", "椅", "柜", "沙发", "马桶", "洗手", "淋浴", "浴缸", "厨房",
                   "冰箱", "洗衣", "阳台", "衣柜", "书架", "电视", "餐桌", "水槽", "灶"]
MM_RE = re.compile(r"\d{3,5}\s*mm")


def capability_scores(scene):
    feats = scene.get("features", [])
    basis_all = " ".join(str(f.get("basis", "")) for f in feats)
    anns = [a for f in feats for a in (f.get("dimension_annotations") or [])]

    # 1. floorplan
    has_floorplan = ("户型图" in basis_all) or any(
        a.get("kind") in ("floorplan_dimension", "floorplan_area") for a in anns)
    # 2. scale reference: mm dimensions are stronger than m2 areas
    mm_anns = [a for a in anns if a.get("unit") == "mm" or MM_RE.search(str(a.get("context", "")))]
    m2_anns = [a for a in anns if a.get("unit") == "m2"]
    scale_ref = bool(mm_anns) or bool(m2_anns)
    # 3. multi view
    n_img = scene.get("n_images", 0)
    photo_refs = set()
    for f in feats:
        for p in (f.get("photo_paths") or []):
            photo_refs.add(p)
    multi_view = n_img >= 8 and len(photo_refs) >= 2
    # 4. matchable furniture: named concrete objects
    named = [f for f in feats if any(w in str(f.get("name", "")) + basis_all for w in FURNITURE_WORDS)]
    matchable = len(named) >= 1
    # 5. dimension annotations
    n_ann = len(anns)
    # 6. independent GT: none in this dataset
    independent_gt = False  # gt_policy = NO_INDEPENDENT_METRIC_GT for all

    caps = {
        "floorplan": bool(has_floorplan),
        "scale_ref": bool(scale_ref),
        "multi_view": bool(multi_view),
        "matchable_furniture": bool(matchable),
        "dim_annotations": n_ann > 0,
        "independent_gt": independent_gt,
    }
    # Weighted score: floorplan dimension (mm) strongest; independent_gt would be
    # decisive but is absent. Max realistic score < 6 because no GT.
    score = (2.5 * bool(mm_anns) + 1.5 * bool(has_floorplan) + 1.0 * bool(m2_anns)
             + 1.0 * multi_view + 0.8 * matchable + 0.5 * min(n_ann, 3)
             + 0.3 * (n_img >= 12))
    detail = {
        "property_id": scene["property_id"],
        "title": scene.get("title", ""),
        "property_dir": scene.get("property_dir", ""),
        "n_images": n_img,
        "n_features": len(feats),
        "n_dim_annotations": n_ann,
        "n_mm_annotations": len(mm_anns),
        "n_m2_annotations": len(m2_anns),
        "n_cross_view_refs": len(photo_refs),
        "capabilities": caps,
        "capability_count": sum(caps.values()),
        "score": round(score, 2),
        "gt_policy": scene.get("gt_policy", ""),
        "features": [{"name": f.get("name"), "recognized_value": f.get("recognized_value"),
                      "confidence": f.get("confidence"), "provenance": f.get("provenance"),
                      "basis": str(f.get("basis", ""))[:220],
                      "photo_paths": f.get("photo_paths", []),
                      "dimension_annotations": f.get("dimension_annotations", [])}
                     for f in feats],
        "floorplan_hint_m": [a for a in anns if a.get("unit") in ("mm", "m2")],
        "images": scene.get("images", []),
    }
    return detail


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n", type=int, default=8, help="number of scenes to select (5-10)")
    args = ap.parse_args()
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf8"))
    scenes = manifest["scenes"]

    ranked = sorted((capability_scores(s) for s in scenes),
                    key=lambda d: (-d["score"], -d["capability_count"], -d["n_images"]))
    selected = ranked[:args.n]

    out = {
        "contract_version": "housing-selection-1.0",
        "source_manifest": str(args.manifest),
        "read_only": True,
        "fabricated_gt": False,
        "has_independent_metric_gt": False,
        "selection_purpose": "qualitative method development + minimal human measurement; "
                             "NOT Level-M MAPE leaderboard",
        "scoring_note": "max realistic score < 6 because independent_gt is absent for all; "
                        "floorplan mm dimension weighted highest",
        "n_total": len(scenes),
        "n_selected": len(selected),
        "selected": selected,
        "capability_matrix": [{k: d[k] for k in ("property_id", "title", "score",
                                                  "capabilities", "n_images",
                                                  "n_dim_annotations")} for d in ranked],
    }
    outdir = Path(args.out_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "research_scenes.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf8")

    # HTML preview: relative paths, no upload, no GT fabrication.
    def esc(x):
        return str(x).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

    rows = []
    for d in selected:
        caps = d["capabilities"]
        chips = " ".join(
            f'<span class="chip {"on" if v else "off"}">{esc(k)}</span>'
            for k, v in caps.items())
        imgs = []
        for im in d["images"][:6]:
            rel = im["rel_path"].replace("\\", "/")
            # rel_path is relative to Desktop/房屋; preview html lives there too
            imgs.append(f'<img src="../{esc(rel)}" loading="lazy" alt="{esc(im["file"])}">')
        feats_html = "".join(
            f'<li><b>{esc(f["name"])}</b>: {esc(f["recognized_value"])} '
            f'(conf={esc(f["confidence"])}, prov={esc(f["provenance"])})</li>'
            for f in d["features"])
        rows.append(f"""
        <section class="scene">
          <h2>{esc(d['title'])} <small>{esc(d['property_id'])} — score {d['score']}</small></h2>
          <div class="chips">{chips}</div>
          <p>{d['n_images']} 图 / {d['n_features']} 特征 / {d['n_dim_annotations']} 尺寸标注
             (mm={d['n_mm_annotations']}, m²={d['n_m2_annotations']}) / 跨视角引用={d['n_cross_view_refs']}</p>
          <p class="warn">GT: {esc(d['gt_policy'])} — 无独立米制真值，只能作弱监督/定性验证</p>
          <ul>{feats_html}</ul>
          <div class="gallery">{''.join(imgs)}</div>
        </section>""")

    html = f"""<!doctype html><html lang="zh"><head><meta charset="utf-8">
<title>研究房源场景筛选（只读）</title>
<style>
body{{font-family:system-ui,"Microsoft YaHei",sans-serif;background:#f7f8fa;color:#1f2329;margin:0;padding:24px}}
h1{{font-size:22px}} h2{{font-size:16px;margin:0 0 8px}} small{{color:#888;font-weight:normal}}
.scene{{background:#fff;border:1px solid #e5e6eb;border-radius:10px;padding:16px;margin:14px 0}}
.chips .chip{{display:inline-block;font-size:12px;padding:2px 8px;border-radius:10px;margin:2px}}
.chip.on{{background:#e8f3ff;color:#1d6fd0}} .chip.off{{background:#f2f3f5;color:#999}}
.warn{{color:#c0392b;font-size:13px}}
.gallery{{display:flex;gap:8px;flex-wrap:wrap;margin-top:10px}}
.gallery img{{width:150px;height:110px;object-fit:cover;border:1px solid #ddd;border-radius:6px}}
ul{{font-size:13px;color:#444;padding-left:18px}}
</style></head><body>
<h1>研究房源场景筛选 — 前 {len(selected)} / {len(scenes)} 套（只读预览）</h1>
<p class="warn">全部房源 <b>无独立米制真值</b>：户型图 mm/㎡ 为弱监督，识别值为 vision 模型预测。
不得进入 Level-M 定量 MAPE 主表；用途为定性方法开发与最小化人工测量。</p>
{''.join(rows)}
</body></html>"""
    (outdir / "research_scenes_preview.html").write_text(html, encoding="utf8")

    print(json.dumps({
        "n_total": len(scenes), "n_selected": len(selected),
        "selected_ids": [d["property_id"] for d in selected],
        "has_independent_gt": False,
        "out": str(outdir / "research_scenes.json"),
        "preview": str(outdir / "research_scenes_preview.html"),
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
