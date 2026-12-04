"""Build a one-file file:// Viewer from already frozen local blind artifacts.

This is a presentation export. It reads no Ground Truth and never changes a
frozen prediction file; its output is a separate standalone HTML artifact.
"""
from __future__ import annotations

import base64
import argparse
import csv
import hashlib
import json
import math
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "viewer_v25_metric.html"
MANIFEST = ROOT / "REVIEW" / "viewer_v25_metric_manifest.json"
RUNTIME = ROOT / "code" / "standalone_viewer_runtime.js"


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _finite(value: object) -> bool:
    return not isinstance(value, float) or math.isfinite(value)


def _json_safe(value: object) -> tuple[object, int]:
    """Return strict-JSON data, replacing non-finite floats with null."""
    if isinstance(value, float):
        return (value, 0) if math.isfinite(value) else (None, 1)
    if isinstance(value, list):
        out = []
        count = 0
        for item in value:
            safe, n = _json_safe(item)
            out.append(safe)
            count += n
        return out, count
    if isinstance(value, dict):
        out = {}
        count = 0
        for key, item in value.items():
            safe, n = _json_safe(item)
            out[key] = safe
            count += n
        return out, count
    return value, 0


def _remove_invalid_projection_edges(annotations: dict) -> int:
    """Drop viewer-only 2D projection edges with NaN/Inf pixel coordinates."""
    removed = 0
    for view in annotations.get("views", []):
        edges = view.get("edges")
        if not isinstance(edges, list):
            continue
        kept = []
        for edge in edges:
            polyline = edge.get("polyline_px") if isinstance(edge, dict) else None
            invalid = False
            if isinstance(polyline, list):
                stack = list(polyline)
                while stack:
                    item = stack.pop()
                    if isinstance(item, float) and not math.isfinite(item):
                        invalid = True
                        break
                    if isinstance(item, (list, tuple)):
                        stack.extend(item)
            if invalid:
                removed += 1
            else:
                kept.append(edge)
        view["edges"] = kept
    return removed


def build(out: Path | None = None, manifest_path: Path | None = None,
          predictions_override: Path | None = None,
          project_root: Path | None = None) -> dict:
    project_root = (project_root or ROOT).resolve()
    out = out or (project_root / "viewer_v25_metric.html")
    manifest_path = manifest_path or (project_root / "REVIEW" / "viewer_v25_metric_manifest.json")
    runtime_path = project_root / "code" / "standalone_viewer_runtime.js"
    if not runtime_path.is_file():
        runtime_path = RUNTIME
    if out.exists() or manifest_path.exists():
        raise FileExistsError("refusing to overwrite the standalone local Viewer")

    v25_predictions_path = project_root / "predictions_v2_5.json"
    predictions_path = (predictions_override.resolve() if predictions_override is not None else
                        v25_predictions_path if v25_predictions_path.is_file() else project_root / "predictions.json")
    strict_overlay_path = project_root / "dimension_overlay.json"
    annotation_path = strict_overlay_path if strict_overlay_path.is_file() else project_root / "dimension_annotations.json"
    ply_path = project_root / "room_cloud_rgb.ply"
    image_list_path = project_root / "inference_image_list.csv"
    for path in (predictions_path, annotation_path, ply_path, image_list_path, runtime_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    ply = ply_path.read_bytes()
    header_end = ply.find(b"end_header")
    if header_end < 0:
        raise RuntimeError("PLY header terminator is missing")
    after_header = header_end + len(b"end_header")
    if ply[after_header:after_header + 2] == b"\r\n":
        data_start = after_header + 2
    elif ply[after_header:after_header + 1] == b"\n":
        data_start = after_header + 1
    else:
        raise RuntimeError("PLY header has no newline after end_header")
    header = ply[:data_start].decode("ascii")
    if "format binary_little_endian 1.0" not in header:
        raise RuntimeError("standalone viewer currently expects binary little-endian PLY")
    match = re.search(r"^element vertex (\d+)$", header, re.MULTILINE)
    if not match:
        raise RuntimeError("PLY vertex count is missing")
    vertex_count = int(match.group(1))
    type_sizes = {"float": 4, "float32": 4, "uchar": 1, "uint8": 1,
                  "char": 1, "int": 4, "uint": 4, "double": 8}
    offsets: dict[str, int] = {}
    stride = 0
    for line in header.splitlines():
        fields = line.split()
        if len(fields) == 3 and fields[0] == "property":
            typ, name = fields[1], fields[2]
            if typ not in type_sizes:
                raise RuntimeError(f"unsupported PLY property type: {typ}")
            offsets[name] = stride
            stride += type_sizes[typ]
    needed = {"x", "y", "z", "red", "green", "blue"}
    if not needed.issubset(offsets) or stride != 15:
        raise RuntimeError(f"unexpected colored PLY layout (stride={stride}, props={sorted(offsets)})")
    raw_points = ply[data_start:]
    if len(raw_points) != vertex_count * stride:
        raise RuntimeError("PLY vertex payload length does not match its header")

    with image_list_path.open(encoding="utf-8-sig", newline="") as stream:
        view_rows = list(csv.DictReader(stream))
    image_payload: dict[str, str] = {}
    image_hashes: dict[str, str] = {}
    for row in view_rows:
        source = project_root / "blind_input" / row["original_path"]
        if not source.is_file():
            raise FileNotFoundError(source)
        data = source.read_bytes()
        mime = "image/png" if source.suffix.lower() == ".png" else "image/jpeg"
        image_payload[row["observation_id"]] = f"data:{mime};base64," + base64.b64encode(data).decode("ascii")
        image_hashes[row["observation_id"]] = sha256(data)

    annotations = json.loads(annotation_path.read_text(encoding="utf-8"))
    removed_invalid_projection_edges = _remove_invalid_projection_edges(annotations)
    payload = {
        "predictions": json.loads(predictions_path.read_text(encoding="utf-8")),
        "annotations": annotations,
        "views": view_rows,
        "images": image_payload,
        "camera_poses": (json.loads((project_root/"camera_poses.json").read_text(encoding="utf-8")).get("poses", [])
                         if (project_root/"camera_poses.json").is_file() else []),
        "evaluation_participation": {},
        "ply": {"vertices": vertex_count, "stride": stride,
                "offsets": {name: offsets[name] for name in ("x", "y", "z", "red", "green", "blue")},
                "data_b64": base64.b64encode(raw_points).decode("ascii")},
    }
    evaluation_path=project_root/"evaluation_report"/"evaluation_report.json"
    if evaluation_path.is_file():
        evaluation=json.loads(evaluation_path.read_text(encoding="utf-8"))
        matched=evaluation.get("furniture_dimensions",{}).get("matched_axis_rows",[])
        skipped=evaluation.get("furniture_dimensions",{}).get("skipped",[])
        for obj in payload["predictions"].get("objects",[]):
            pid=obj["physical_object_id"]
            rows=[r for r in matched if r.get("physical_object_id")==pid]
            reasons=sorted({r.get("reason","") for r in skipped if r.get("physical_object_id")==pid and r.get("reason")})
            payload["evaluation_participation"][pid]={
                "status":"included" if rows else "not_compared",
                "evaluated_axes":sorted({r.get("measurement_axis") for r in rows if r.get("measurement_axis")}),
                "reason":None if rows else ("; ".join(reasons) if reasons else "no confirmed exact-object GT mapping"),
                "n_axis_rows":len(rows)}
    payload, nonfinite_values_replaced = _json_safe(payload)
    embedded_json = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    embedded_json = embedded_json.replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e")

    shell = r'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>GeoFactor Office V2.5 · Navigable Local Viewer</title>
<style>
:root{color-scheme:dark;--bg:#0c1118;--panel:#141c26;--line:#263341;--muted:#97a9b8;--ink:#e8f0f5;--teal:#59d4c1}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.4 system-ui,Segoe UI,Arial,sans-serif}
header{height:58px;padding:10px 18px;border-bottom:1px solid var(--line);display:flex;align-items:center;justify-content:space-between}header strong{font-size:16px}.status{color:var(--muted);font-size:12px}
main{height:calc(100vh - 58px);display:grid;grid-template-columns:minmax(420px,1fr) 350px}#scene{width:100%;height:100%;display:block;background:radial-gradient(ellipse at 50% 42%,#182330,#0a0f15 70%);touch-action:none}
#viewport{position:relative;min-height:400px}#sceneOverlay{position:absolute;inset:0;width:100%;height:100%;pointer-events:none}.actions{position:absolute;top:14px;left:14px;display:flex;gap:8px;z-index:2;flex-wrap:wrap}.hint{position:absolute;bottom:12px;left:15px;color:#a8b8c3;font-size:12px;background:#0b1119d9;padding:7px 10px;border-radius:6px;pointer-events:none}
button{background:#1b2b37;color:var(--ink);border:1px solid #385064;border-radius:8px;padding:7px 11px;cursor:pointer}button:hover{border-color:var(--teal)}
#side{background:var(--panel);border-left:1px solid var(--line);overflow:auto;padding:14px}.card{background:#0f161e;border:1px solid var(--line);border-radius:10px;padding:10px;margin-bottom:12px}.panel-title{font-size:15px;font-weight:700;margin:0 0 10px}
.muted{color:var(--muted);font-size:12px}.banner{font-size:11px;color:#e7c98c;background:#2a2417;border:1px solid #574726;border-radius:7px;padding:7px;margin-bottom:10px}
#photoBox{position:relative;width:100%;height:260px;background:#070b10;border-radius:7px;overflow:hidden}#photo{width:100%;height:100%;object-fit:contain}#photoOverlay{position:absolute;inset:0;width:100%;height:100%;pointer-events:none}
select{width:100%;padding:7px;background:#0b1117;color:var(--ink);border:1px solid #263341;border-radius:6px;margin-bottom:8px}#selectedInfo{white-space:pre-wrap;color:#dce6eb;font-size:12px;margin-top:8px}
#filters{display:grid;grid-template-columns:1fr 1fr;gap:4px}.filter{display:flex;gap:5px;align-items:center;font-size:12px;color:#d6e0e6}.filter span{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
#objects{display:flex;flex-direction:column;gap:6px;max-height:42vh;overflow:auto}.obj{text-align:left;border:1px solid var(--line);border-radius:7px;padding:8px;background:#101821}.obj.selected{border-color:var(--teal);box-shadow:0 0 0 1px #59d4c144}.obj.inview{border-left:3px solid #59d4c1}.obj small{display:block;color:var(--muted);font-size:11px;margin-top:3px}
.row{display:flex;align-items:center;gap:8px;margin:7px 0;color:#d6e0e6}.axis-key{display:flex;gap:10px;margin-top:7px;font-size:11px;color:var(--muted)}.swatch{width:9px;height:9px;display:inline-block;border-radius:50%;margin-right:4px}
@media(max-width:850px){main{grid-template-columns:1fr;grid-template-rows:58vh 1fr;height:auto}#side{border-left:0;border-top:1px solid var(--line)}}
</style></head><body>
<header><strong>GeoFactor Office V2.5 · Navigable Local Viewer</strong><span class="status" id="status">正在读取内嵌本地点云…</span></header>
<main><section id="viewport"><canvas id="scene"></canvas><canvas id="sceneOverlay"></canvas><div class="actions"><button id="fit">适配场景</button><button id="walk">进入房间</button><button id="orbit">Orbit 模式</button></div><div class="hint">Orbit：左拖旋转/右拖平移/滚轮缩放；Walkthrough：WASD 移动、Q/E 升降、鼠标拖动转向、Esc 退出；点击物体聚焦</div></section>
<aside id="side"><div class="banner" id="scaleBanner">本文件内嵌冻结预测、RGB 点云、23 张照片/视频关键帧与三维投影线；只显示实际观察点，不合成不可见表面。</div>
<section class="card"><h2 class="panel-title">二维照片联动</h2><select id="viewSelect"></select><div id="photoBox"><img id="photo" alt="linked office view"><canvas id="photoOverlay"></canvas></div><div class="muted" id="photoCaption"></div><div class="row"><input id="showProjection" type="checkbox" checked><label for="showProjection">仅显示当前选中实例的严格筛选投影线</label></div><div id="selectedInfo">选择一个物理实例；当前照片只叠加该实例的可见边。</div></section>
<section class="card"><h2 class="panel-title">场景图层</h2>
<div class="row"><label for="pointMode">点云颜色</label><select id="pointMode"><option value="rgb" selected>真实 RGB</option><option value="gray">灰白观察点</option><option value="off">隐藏</option></select></div>
<div class="row"><label for="pointSize">点大小</label><input id="pointSize" type="range" min="1" max="8" step="0.5" value="2"></div>
<div class="row"><label for="pointAlpha">点云透明度</label><input id="pointAlpha" type="range" min="0.2" max="1" step="0.05" value="1"></div>
<div class="row"><input id="showEdges" type="checkbox" checked><label for="showEdges">家具 3D 框/墙面平面</label></div>
<div class="row"><input id="showAxes" type="checkbox"><label for="showAxes">家具 L/W/H 方向轴</label></div>
<div class="row"><input id="showNames" type="checkbox"><label for="showNames">家具名称标签</label></div>
<div class="row"><input id="show3dDimensions" type="checkbox"><label for="show3dDimensions">3D 尺寸标签（估计米制）</label></div>
<div class="row"><input id="showCameraPoses" type="checkbox"><label for="showCameraPoses">相机位姿标记</label></div>
<div class="row"><input type="checkbox" disabled><label>表面网格（未可靠恢复）</label></div>
<div class="row"><input type="checkbox" disabled><label>房间闭合包络（未观测，不生成）</label></div>
<div class="axis-key"><span><i class="swatch" style="background:#eb2d2d"></i>L</span><span><i class="swatch" style="background:#1ec846"></i>W</span><span><i class="swatch" style="background:#2869f5"></i>H</span></div><div id="filters"></div></section>
<section><h2 class="panel-title">物理实例</h2><div id="objects"></div></section></aside></main>
<script id="payload" type="application/json">__PAYLOAD__</script><script>
__RUNTIME__
</script></body></html>
'''
    html = shell.replace("__PAYLOAD__", embedded_json).replace("__RUNTIME__", runtime_path.read_text(encoding="utf-8"))
    encoded = html.encode("utf-8")
    out.write_bytes(encoded)
    manifest = {"viewer": out.name, "viewer_sha256": sha256(encoded), "viewer_bytes": len(encoded),
                "mode": "single file; no module imports, fetch, XHR or HTTP server required",
                "strict_json": True,
                "nonfinite_values_replaced_with_null": nonfinite_values_replaced,
                "invalid_projection_edges_omitted_from_viewer_overlay": removed_invalid_projection_edges,
                "ground_truth_used": False, "embedded_view_count": len(view_rows),
                "embedded_image_sha256": image_hashes,
                "embedded_sources": {p.name: sha256(p.read_bytes()) for p in
                                     (predictions_path, annotation_path, ply_path, image_list_path)}}
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,default=OUT)
    parser.add_argument("--manifest",type=Path,default=MANIFEST)
    parser.add_argument("--predictions",type=Path,default=None,
                        help="optional frozen V2.5 viewer prediction JSON")
    parser.add_argument("--root",type=Path,default=ROOT,
                        help="case/project root containing predictions, annotations, PLY and blind_input")
    args=parser.parse_args()
    result = build(args.out,args.manifest,args.predictions,args.root)
    print(json.dumps({"status": "BUILT_FILE_OPENABLE_VIEWER", "viewer": str(args.out),
                      "bytes": result["viewer_bytes"], "views": result["embedded_view_count"]}, ensure_ascii=False))
