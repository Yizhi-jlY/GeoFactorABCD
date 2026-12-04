from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from export_association_table import export


class AssociationTableTests(unittest.TestCase):
    def test_export_keeps_observation_and_physical_ids_separate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            assoc = root / "associations.json"
            views = root / "views.csv"
            out = root / "table.csv"
            assoc.write_text(json.dumps({"observation_associations": [{
                "observation_id": "vid:01:f000001|inst:000", "physical_object_id": "R01_sofa_01",
                "room_id": "R01", "room_type_semantic": "living room", "view_id": "vid:01:f000001",
                "local_observation_index": 0, "category": "sofa", "name": "sofa",
                "bbox_px": [1, 2, 3, 4], "visible": "partial", "truncated": False,
                "mask_score": 0.9, "observed_point_count": 25, "occlusion_relations": []}]}))
            views.write_text("observation_id,source_kind,source_video,timestamp_ms\n"
                             "vid:01:f000001,video_keyframe,01,33.3\n")
            self.assertEqual(export(assoc, views, out), 1)
            text = out.read_text(encoding="utf-8-sig")
            self.assertIn("vid:01:f000001|inst:000", text)
            self.assertIn("R01_sofa_01", text)
            self.assertIn("33.3", text)
            with self.assertRaises(FileExistsError):
                export(assoc, views, out)


if __name__ == "__main__":
    unittest.main()
