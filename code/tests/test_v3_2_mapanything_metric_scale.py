import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "v3_2"))
for _module_name in ("all_object_error_review", "development_scale_ablation", "development_geometry_scale_fit", "floorplan_metric_scale", "mapanything_metric_scale", "metric_scale_workflow", "qwen_prior_metric_scale", "metric_dimensions"):
    sys.modules.pop(_module_name, None)
from mapanything_metric_scale import _build_metric_predictions, _fit_similarity


class MapAnythingMetricScaleTests(unittest.TestCase):
    def test_similarity_recovers_metric_scale_from_corresponding_camera_centers(self):
        rng = np.random.default_rng(19)
        src = rng.normal(size=(12, 3))
        angle = .37
        rotation = np.asarray([[math.cos(angle), -math.sin(angle), 0],
            [math.sin(angle), math.cos(angle), 0], [0, 0, 1]], dtype=float)
        expected_scale = 2.83
        offset = np.asarray([.7, -1.2, .3])
        dst = expected_scale * (src @ rotation.T) + offset
        fit = _fit_similarity(src, dst)
        self.assertAlmostEqual(fit["scale_dst_units_per_src_unit"], expected_scale, places=6)
        self.assertLess(fit["camera_center_residual_p95_dst_units"], 1e-5)

    def test_scale_only_candidate_outputs_point_dimensions_without_confidence_scores(self):
        base = {"ground_truth_used": False, "scale_confidence": "low", "scale_ci95": [1, 4],
            "objects": [{"physical_object_id": "obj", "relative_dimensions": {"L": .2, "W": .1, "H": .3},
                "scale_confidence": "low", "dimension_confidence": {"L": .9, "W": .8, "H": .7},
                "axis_segments_metric": [{"axis": "L", "relative_length_vggt_units": .2,
                    "relative_endpoints_vggt_units": [[0, 0, 0], [.2, 0, 0]]}]}]}
        candidate = _build_metric_predictions(base, 2.5, {"route": "mapanything_test"})
        obj = candidate["objects"][0]
        self.assertEqual(obj["estimated_dimensions_m"], {"L": .5, "W": .25, "H": .75})
        self.assertNotIn("scale_confidence", candidate)
        self.assertNotIn("scale_ci95", candidate)
        self.assertNotIn("scale_confidence", obj)
        self.assertNotIn("dimension_confidence", obj)
        self.assertEqual(obj["axis_segments_metric"][0]["estimated_length_m"], .5)
        self.assertEqual(obj["axis_segments_metric"][0]["estimated_endpoints_m"], [[0, 0, 0], [.5, 0, 0]])

    def test_reprojection_refined_extents_override_stale_relative_dimensions(self):
        base = {"ground_truth_used": False, "objects": [{
            "physical_object_id": "obj", "center": [0, 0, 0],
            "local_axes": {"L": [1, 0], "W": [0, 1], "H": [0, 0, 1]},
            "relative_dimensions": {"L": .2, "W": .1, "H": .3},
            "observed_extent": {"L": .25, "W": None, "H": .15},
            "dimensions": {
                "L": {"observed_extent_relative": .25, "reprojection_refined": True},
                "W": {"observed_extent_relative": None, "reprojection_refined": True},
                "H": {"observed_extent_relative": .15, "reprojection_refined": True}},
            "axis_segments_metric": [
                {"axis": "L", "relative_length_vggt_units": .2,
                 "relative_endpoints_vggt_units": [[-.1, 0, 0], [.1, 0, 0]]},
                {"axis": "W", "relative_length_vggt_units": .1},
                {"axis": "H", "relative_length_vggt_units": .3}] }]}
        candidate = _build_metric_predictions(base, 2.5, {"route": "mapanything_test"})
        obj = candidate["objects"][0]
        self.assertEqual(obj["estimated_dimensions_m"], {"L": .625, "W": None, "H": .375})
        self.assertEqual(obj["relative_dimensions"], {"L": .25, "W": None, "H": .15})
        self.assertEqual([segment["axis"] for segment in obj["axis_segments_metric"]], ["L", "H"])
        self.assertEqual(obj["axis_segments_metric"][0]["estimated_length_m"], .625)
        self.assertEqual(obj["axis_segments_metric"][0]["relative_endpoints_vggt_units"],
            [[-.125, 0.0, 0.0], [.125, 0.0, 0.0]])


if __name__ == "__main__":
    unittest.main()
