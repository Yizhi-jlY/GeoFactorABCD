from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from recover_saved_artifacts import _copy_new
from annotate_projected_dimensions import _corners
from export_scene_glb import _corners as _glb_corners


class RecoveryGuardTests(unittest.TestCase):
    def test_copy_new_refuses_to_replace_existing_artifact(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source.txt"
            destination = root / "destination.txt"
            source.write_text("new")
            destination.write_text("preserve")
            with self.assertRaises(FileExistsError):
                _copy_new(source, destination)
            self.assertEqual(destination.read_text(), "preserve")

    def test_projected_obb_embeds_horizontal_axes_in_xyz(self):
        obj = {"center": [1.0, 2.0, 3.0],
               "local_axes": {"L": [1.0, 0.0], "W": [0.0, 1.0], "H": [0.0, 0.0, 1.0]},
               "dimensions": {k: {"observed_extent_relative": n} for k, n in
                              (("L", 2.0), ("W", 1.0), ("H", 0.5))}}
        corners, dims, _ = _corners(obj, scale_reliable=False)
        self.assertEqual(corners.shape, (8, 3))
        self.assertAlmostEqual(float(corners[:, 2].max() - corners[:, 2].min()), 0.5)
        self.assertEqual(dims["L"], 2.0)

    def test_glb_obb_embeds_horizontal_axes_in_xyz(self):
        obj = {"center": [1.0, 2.0, 3.0],
               "local_axes": {"L": [1.0, 0.0], "W": [0.0, 1.0], "H": [0.0, 0.0, 1.0]},
               "observed_extent": {"L": 2.0, "W": 1.0, "H": 0.5}}
        corners = _glb_corners(obj)
        self.assertEqual(corners.shape, (8, 3))
        self.assertAlmostEqual(float(corners[:, 2].max() - corners[:, 2].min()), 0.5)


if __name__ == "__main__":
    unittest.main()
