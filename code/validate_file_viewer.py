"""Validate the single-file file:// Viewer and the embedded frozen local assets."""
from __future__ import annotations

import base64
import hashlib
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

from evaluator import verify_frozen

ROOT = Path(__file__).resolve().parents[1]


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def validate() -> dict:
    html_path = ROOT / "viewer.html"
    manifest_path = ROOT / "REVIEW" / "viewer_standalone_manifest.json"
    html_bytes = html_path.read_bytes()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if digest(html_bytes) != manifest["viewer_sha256"]:
        raise RuntimeError("standalone HTML SHA-256 differs from its manifest")
    html = html_bytes.decode("utf-8")
    if "<script type=\"module\"" in html or "fetch(" in html or "XMLHttpRequest" in html:
        raise RuntimeError("standalone viewer still depends on modules or network-style data loading")
    if "src=\"http" in html or "href=\"http" in html:
        raise RuntimeError("standalone viewer references an external resource")

    payload_text = html.split('<script id="payload" type="application/json">', 1)[1].split("</script>", 1)[0]
    payload = json.loads(payload_text)
    view_count = len(payload["views"])
    image_count = len(payload["images"])
    points = payload["ply"]["vertices"]
    point_bytes = base64.b64decode(payload["ply"]["data_b64"])
    if image_count != view_count or view_count != manifest["embedded_view_count"]:
        raise RuntimeError("embedded photo/view counts do not agree")
    if len(point_bytes) != points * payload["ply"]["stride"]:
        raise RuntimeError("embedded RGB PLY byte length does not match vertex count")
    stride = payload["ply"]["stride"]
    offsets = payload["ply"]["offsets"]
    rgb_means = {name: sum(point_bytes[offsets[name]::stride]) / points
                 for name in ("red", "green", "blue")}
    if min(rgb_means.values()) < 20:
        raise RuntimeError(f"embedded RGB values are unexpectedly dark: {rgb_means}")
    for view_id, uri in payload["images"].items():
        encoded = uri.split(",", 1)[1]
        image = base64.b64decode(encoded)
        if digest(image) != manifest["embedded_image_sha256"][view_id]:
            raise RuntimeError(f"embedded photo hash mismatch: {view_id}")

    for name, expected in manifest["embedded_sources"].items():
        source = ROOT / name
        if digest(source.read_bytes()) != expected:
            raise RuntimeError(f"standalone HTML source changed since build: {name}")

    runtime = html.rsplit("<script>\n", 1)[1].split("\n</script>", 1)[0]
    node = shutil.which("node")
    if not node:
        raise RuntimeError("Node.js is required to syntax-check the inline viewer runtime")
    with tempfile.NamedTemporaryFile("w", suffix=".js", encoding="utf-8", delete=False) as stream:
        stream.write(runtime)
        runtime_path = Path(stream.name)
    try:
        result = subprocess.run([node, "--check", str(runtime_path)], capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError("inline viewer JavaScript syntax error: " + result.stderr[-1200:])
    finally:
        runtime_path.unlink(missing_ok=True)

    freeze = verify_frozen(ROOT)
    report = {"status": "FILE_OPENABLE_VIEWER_VALIDATED", "viewer": html_path.name,
              "viewer_sha256": manifest["viewer_sha256"], "viewer_bytes": len(html_bytes),
              "embedded_photo_count": image_count, "embedded_rgb_point_count": points,
              "embedded_rgb_channel_mean": rgb_means,
              "embedded_prediction_objects": len(payload["predictions"].get("objects", [])),
              "external_requests_or_modules": False, "inline_javascript_syntax": "passed",
              "frozen_prediction_hashes_valid": True,
              "frozen_prediction_file_count": freeze["n_prediction_files"],
              "ground_truth_used": False}
    out = ROOT / "REVIEW" / "viewer_open_validation.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    result = validate()
    print(json.dumps(result, ensure_ascii=False))
