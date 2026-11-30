"""Contract tests for the REAL ARKitScenes 3DOD JSON loader (Level M, GT separation)."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from geofactor.data import arkitscenes


def _sample_json():
    # obbAligned in METRES (official evaluator uses this); obb in centimetres.
    return {
        "data": [{
            "uid": "abc", "label": "table",
            "segments": {
                "obbAligned": {
                    "axesLengths": [1.2, 0.8, 0.75],
                    "centroid": [2.0, 0.5, -1.0],
                    "normalizedAxes": [1, 0, 0, 0, 1, 0, 0, 0, 1],
                },
                "obb": {"axesLengths": [120.0, 80.0, 75.0]},
            },
        }],
        "skipped": False,
    }


class TestArkitRealContract(unittest.TestCase):
    def test_load_3dod_json_uses_obb_aligned_metres(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "sid_3dod_annotation.json"
            p.write_text(json.dumps(_sample_json()), encoding="utf8")
            rows = arkitscenes.load_3dod_json(p)
        self.assertEqual(len(rows), 1)
        r = rows[0]
        self.assertEqual(r["label"], "table")
        self.assertEqual(r["size_m"], [0.75, 0.8, 1.2])  # sorted, metres
        self.assertAlmostEqual(max(r["axes_lengths_m"]), 1.2)
        self.assertEqual(len(r["corners_world"]), 8)

    def test_corners_are_around_center(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "sid_3dod_annotation.json"
            p.write_text(json.dumps(_sample_json()), encoding="utf8")
            rows = arkitscenes.load_3dod_json(p)
        corners = np.asarray(rows[0]["corners_world"])
        center = np.asarray(rows[0]["center_world_m"])
        self.assertAlmostEqual(float(corners.mean(0)[0]), float(center[0]), places=6)
        # longest extent along x = 1.2 m
        self.assertAlmostEqual(float(np.ptp(corners[:, 0])), 1.2, places=6)

    def test_size_prior(self):
        rows = arkitscenes.load_3dod_json.__wrapped__ if hasattr(arkitscenes.load_3dod_json, "__wrapped__") else None
        # direct prior from synthetic rows
        fake = [{"label": "chair", "size_m": [0.5, 0.5, 1.0]},
                {"label": "chair", "size_m": [0.4, 0.4, 0.9]}]
        prior = arkitscenes.size_prior_from_3dod(fake)
        self.assertEqual(prior["chair"]["n"], 2)
        self.assertAlmostEqual(prior["chair"]["median_m"], 0.95)

    def test_gt_separation_refuses_placeholder_pose(self):
        # scene_from_annotations must refuse a missing trajectory pose (no GT leakage).
        rows = [{"video_id": "sid", "frame": "100", "label": "table",
                 "object_id": "abc", "corners": np.zeros((8, 3))}]
        with self.assertRaises(ValueError):
            arkitscenes.scene_from_annotations(rows, "sid", [1, 0, 0, 0, 1, 0, 128, 96],
                                               "img", {}, init_q={"o0": [0] * 7})


if __name__ == "__main__":
    unittest.main()
