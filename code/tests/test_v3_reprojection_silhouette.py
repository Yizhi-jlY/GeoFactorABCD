import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "v3_geometry"))
from refine_v3_objects_from_slam import (
    _box_silhouette_metrics,
    _leave_one_group_out_mask_extent_refine,
    _optimize_box_extents_to_masks,
    _symmetric_silhouette_gate,
)
from planar_aspect_refinement import refine_planar_aspect


class ReprojectionSilhouetteTests(unittest.TestCase):
    def setUp(self):
        self.camera = {"E": np.asarray([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]], dtype=float),
            "K": np.asarray([[100, 0, 100], [0, 100, 100], [0, 0, 1]], dtype=float)}
        self.mask = np.zeros((518, 518), dtype=bool)
        self.mask[90:111, 80:121] = True
        self.views = [{"view_id": "view1", "full_visible": True, "relation_occluded": False,
            "mask": self.mask}, {"view_id": "view2", "full_visible": True, "relation_occluded": False,
            "mask": self.mask.copy()}]
        self.base = {"center": [0, 0, 5], "local_axes": {"L": [1, 0, 0], "W": [0, 0, 1], "H": [0, 1, 0]},
            "observed_extent": {"L": 2.0, "W": .05, "H": 1.0}}

    def test_full_view_mask_coverage_detects_underfit_box(self):
        exact = _box_silhouette_metrics(self.base, self.views, {"view1": self.camera, "view2": self.camera})
        self.assertEqual(exact["view_count"], 2)
        self.assertGreater(exact["median_mask_coverage"], .95)
        too_small = {**self.base, "observed_extent": {"L": 1.6, "W": .05, "H": .8}}
        gate = _symmetric_silhouette_gate(self.base, too_small, self.views,
            {"view1": self.camera, "view2": self.camera})
        self.assertFalse(gate["passed"])
        self.assertEqual(gate["status"], "candidate_underfits_or_misaligns_2d_mask")

    def test_occluded_views_do_not_supply_full_extent_gate(self):
        views = [{**self.views[0], "full_visible": False}, {**self.views[1], "relation_occluded": True}]
        result = _box_silhouette_metrics(self.base, views, {"view1": self.camera, "view2": self.camera})
        self.assertEqual(result["view_count"], 0)
        gate = _symmetric_silhouette_gate(self.base, self.base, views,
            {"view1": self.camera, "view2": self.camera})
        self.assertFalse(gate["passed"])
        self.assertEqual(gate["status"], "insufficient_full_visible_views")

    def test_cropped_partial_object_mask_remains_silhouette_evidence(self):
        partial = [{"view_id": "view1", "full_visible": False, "qwen_instance_visible": "partial",
            "truncated": True, "relation_occluded": False, "mask": self.mask}]
        result = _box_silhouette_metrics(self.base, partial, {"view1": self.camera})
        self.assertEqual(result["view_count"], 1)

    def test_symmetric_mask_fit_expands_underfilled_projected_box(self):
        small = {**self.base, "observed_extent": {"L": 1.6, "W": .05, "H": .8}}
        refined, diagnostic = _optimize_box_extents_to_masks(small, self.views,
            {"view1": self.camera, "view2": self.camera})
        self.assertEqual(diagnostic["status"], "extent_refined_by_symmetric_mask_silhouette")
        self.assertGreater(refined["observed_extent"]["L"], 1.6)
        self.assertGreater(refined["observed_extent"]["H"], .8)
        self.assertGreater(diagnostic["candidate"]["mean_silhouette_iou"],
            diagnostic["initial"]["mean_silhouette_iou"])

    def test_mask_extent_candidate_must_improve_heldout_source_groups(self):
        small = {**self.base, "observed_extent": {"L": 1.6, "W": .05, "H": .8}}
        groups = {f"group{i}": [{**view, "source_group": f"group{i}"}]
            for i, view in enumerate(self.views)}
        # Extend to three independent groups for a leave-one-group-out gate.
        groups["group2"] = [{**self.views[0], "view_id": "view3", "source_group": "group2"}]
        cameras = {"view1": self.camera, "view2": self.camera, "view3": self.camera}
        candidate, diagnostic = _leave_one_group_out_mask_extent_refine(small, groups, cameras,
            axes_to_optimize=("L", "H"))
        self.assertTrue(diagnostic["passed"])
        self.assertIn("mask_extent_refined_with_leave_one_group_out", diagnostic["status"])
        self.assertGreater(candidate["observed_extent"]["L"], 1.6)
        self.assertGreater(candidate["observed_extent"]["H"], .8)

    def test_frontal_planar_mask_corrects_in_plane_aspect_without_gt(self):
        box = {"center": [0, 0, 5],
            "local_axes": {"L": [1, 0, 0], "W": [0, 0, 1], "H": [0, 1, 0]},
            "observed_extent": {"L": 2.0, "W": .05, "H": .8}}
        views = [{**view, "source_group": f"group{i}",
            "qwen_instance_visible": "full",
            "qwen_visual_description": "black frame displaying active screen content"}
            for i, view in enumerate(self.views)]
        too_tall = {**box, "observed_extent": {"L": 2.0, "W": .05, "H": 1.2}}
        candidate, diagnostic = refine_planar_aspect(too_tall, {"category": "monitor"}, views,
            {"view1": self.camera, "view2": self.camera},_optimize_box_extents_to_masks)
        self.assertTrue(diagnostic["applied"])
        self.assertAlmostEqual(candidate["observed_extent"]["H"], 1.0, delta=.08)
        self.assertIn("view1", diagnostic["selected_view_ids"])
        self.assertEqual(diagnostic["ratio_measurement_method"],
            "qwen_confirmed_active_display_face_sam_mask_bbox")
        single_view, single_diagnostic = refine_planar_aspect(too_tall, {"category": "monitor"}, [views[0]],
            {"view1": self.camera})
        self.assertTrue(single_diagnostic["applied"])
        single_gate = _symmetric_silhouette_gate(too_tall, single_view, [views[0]],
            {"view1": self.camera}, tolerance=.06, min_view_count=1)
        self.assertTrue(single_gate["passed"])


if __name__ == "__main__":
    unittest.main()
