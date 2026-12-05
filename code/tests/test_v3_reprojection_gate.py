import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "v3_geometry"))
from annotate_projected_dimensions import _edge_status
from gate_v3_geometry_by_reprojection import _axis_metrics, _compare_object, _global_metrics, _hybrid_object


def rows(statuses, residual):
    return [
        {
            "physical_object_id": "obj",
            "axis": "H",
            "status": status,
            "median_mask_occupancy_distance_px": str(residual),
            "mask_occupancy_tolerance_px": "4.0",
        }
        for status in statuses
    ]


class ReprojectionGateTests(unittest.TestCase):
    def test_primary_edge_status_uses_instance_mask_occupancy(self):
        ext = np.asarray([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]], dtype=float)
        K = np.eye(3)
        depth = np.full((10, 10), np.nan)
        endpoints = (np.asarray([1, 1, 1.]), np.asarray([5, 1, 1.]))
        supported = _edge_status(*endpoints, ext, K, np.eye(3), depth,
            np.ones((10, 10), dtype=bool), (10, 10), False)
        unsupported = _edge_status(*endpoints, ext, K, np.eye(3), depth,
            np.zeros((10, 10), dtype=bool), (10, 10), False)
        self.assertEqual(supported["status"], "visible_matched")
        self.assertEqual(unsupported["status"], "projection_mismatch")
        self.assertIn("curved image edges are not treated", supported["distortion_handling"])

    def test_axis_metrics_excludes_occlusion_and_out_of_frame(self):
        metrics = _axis_metrics(rows(
            ["visible_matched"] * 4 + ["projection_mismatch"] * 2 + ["occluded", "out_of_frame"],
            8.0,
        ))
        self.assertEqual(metrics["in_frame_nonoccluded_edge_count"], 6)
        self.assertAlmostEqual(metrics["match_rate"], 4 / 6)
        self.assertEqual(metrics["residual_edge_count"], 6)
        self.assertEqual(metrics["median_of_edge_mask_occupancy_distances_px"], 8.0)

    def test_global_score_penalizes_misses_and_excludes_occluded_edges(self):
        evidence = []
        for status, distance in [
            ("visible_matched", 0), ("projection_mismatch", 10),
            ("occluded", 200), ("out_of_frame", 300),
        ]:
            evidence.append({"status": status, "median_mask_occupancy_distance_px": str(distance),
                "mask_occupancy_tolerance_px": "4"})
        metrics = _global_metrics(evidence)
        self.assertEqual(metrics["in_frame_nonoccluded_edge_count"], 2)
        self.assertAlmostEqual(metrics["match_rate"], .5)
        self.assertEqual(metrics["median_per_edge_mask_occupancy_distance_px"], 5.0)
        self.assertEqual(metrics["combined_mask_consistency_loss_px"], 7.0)

    def test_keeps_candidate_with_gain_and_no_regression(self):
        base = {"relative_dimensions": {"L": 1.0, "W": 0.5, "H": 2.0}}
        candidate = {"relative_dimensions": {"L": 1.0, "W": 0.5, "H": 2.2}}
        baseline = {("obj", "H"): rows(["visible_matched"] * 3 + ["projection_mismatch"] * 5, 12)}
        refined = {("obj", "H"): rows(["visible_matched"] * 6 + ["projection_mismatch"] * 2, 9)}
        decision = _compare_object("obj", base, candidate, baseline, refined, 5, .05, 2, .05, 1)
        self.assertEqual(decision["decision"], "keep_candidate_axes")

    def test_reverts_candidate_if_any_changed_axis_regresses(self):
        base = {"relative_dimensions": {"L": 1.0, "W": 0.5, "H": 2.0}}
        candidate = {"relative_dimensions": {"L": 1.0, "W": 0.6, "H": 2.2}}
        baseline = {
            ("obj", "W"): rows(["visible_matched"] * 5 + ["projection_mismatch"] * 3, 8),
            ("obj", "H"): rows(["visible_matched"] * 4 + ["projection_mismatch"] * 4, 12),
        }
        refined = {
            ("obj", "W"): rows(["visible_matched"] * 3 + ["projection_mismatch"] * 5, 13),
            ("obj", "H"): rows(["visible_matched"] * 7 + ["projection_mismatch"], 8),
        }
        decision = _compare_object("obj", base, candidate, baseline, refined, 5, .05, 2, .05, 1)
        self.assertEqual(decision["decision"], "partial_axiswise_promotion")
        self.assertEqual(decision["reverted_axes"], ["W"])
        self.assertEqual(decision["promoted_axes"], ["H"])

    def test_reverts_changed_axis_without_enough_evidence(self):
        base = {"relative_dimensions": {"L": 1.0, "W": 0.5, "H": 2.0}}
        candidate = {"relative_dimensions": {"L": 1.0, "W": 0.5, "H": 2.2}}
        baseline = {("obj", "H"): rows(["visible_matched"] * 4, 8)}
        refined = {("obj", "H"): rows(["visible_matched"] * 4, 6)}
        decision = _compare_object("obj", base, candidate, baseline, refined, 5, .05, 2, .05, 1)
        self.assertEqual(decision["reason"], "changed_axes_lack_minimum_projection_evidence")

    def test_hybrid_promotes_horizontal_axes_but_retains_baseline_height(self):
        base = {
            "physical_object_id": "obj", "center": [0, 0, 1], "yaw_rad": 0,
            "local_axes": {"L": [1, 0], "W": [0, 1], "H": [0, 0, 1]},
            "observed_extent": {"L": 1, "W": .5, "H": 2},
            "relative_dimensions": {"L": 1, "W": .5, "H": 2},
        }
        candidate = {
            "physical_object_id": "obj", "center": [.1, .2, 1.5], "yaw_rad": .4,
            "local_axes": {"L": [.92, .39], "W": [-.39, .92], "H": [0, 0, 1]},
            "observed_extent": {"L": 1.2, "W": .6, "H": 3},
            "relative_dimensions": {"L": 1.2, "W": .6, "H": 3},
        }
        hybrid = _hybrid_object(base, candidate, {"L", "W"}, 2.0)
        self.assertEqual(hybrid["center"], [.1, .2, 1])
        self.assertEqual(hybrid["observed_extent"], {"L": 1.2, "W": .6, "H": 2})
        self.assertAlmostEqual(hybrid["axis_segments_metric"][2]["estimated_length_m"], 4.0)


if __name__ == "__main__":
    unittest.main()
