from __future__ import annotations

import unittest
from pathlib import Path


ROOT=Path(__file__).resolve().parents[2]


class ViewerContractTests(unittest.TestCase):
    def test_viewer_loads_rgb_pointcloud_and_exposes_required_controls(self):
        html=(ROOT/"viewer_server.html").read_text(encoding="utf-8")
        for token in ("PLYLoader","./room_cloud_rgb.ply","./predictions.json",
                      "OrbitControls","showEdges","showPointCloud","categoryFilters",
                      "objectList","viewSelect","fitScene","selectObject"):
            with self.subTest(token=token):self.assertIn(token,html)
        self.assertIn("blind_input/",html)
        self.assertIn("physical_object_id",html)
        self.assertIn("uVertical",html)
        self.assertIn("basis_u?.[2]",html)

    def test_standalone_file_viewer_embeds_data_without_fetch_or_modules(self):
        builder=(ROOT/"code"/"build_file_viewer.py").read_text(encoding="utf-8")
        runtime=(ROOT/"code"/"standalone_viewer_runtime.js").read_text(encoding="utf-8")
        self.assertIn('<script id="payload" type="application/json">__PAYLOAD__</script>',builder)
        self.assertIn('data:{mime};base64,',builder)
        self.assertIn('document.getElementById("payload")',runtime)
        self.assertNotIn('<script type="module"',runtime)
        self.assertNotIn("fetch(",runtime)
        self.assertNotIn("XMLHttpRequest",runtime)
        self.assertIn("uVertical",runtime)
        self.assertIn("basis_u?.[2]",runtime)
        self.assertIn("dimension_confidence",runtime)
        self.assertIn("dimension_scope_confidence",runtime)
        self.assertIn("几何${Math.round",runtime)
        self.assertIn("可用视角${Math.round",runtime)


if __name__=="__main__":unittest.main()
