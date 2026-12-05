import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "v3_1"))
from metric_scale_workflow import choose_metric_route


class MetricScaleWorkflowTests(unittest.TestCase):
    def test_no_floorplan_prefers_qwen_prior_and_keeps_mapanything_as_diagnostic(self):
        decision = choose_metric_route(None,
            {"scale_m_per_vggt_unit": 2.95, "status": "qwen_prior"},
            {"scale_m_per_vggt_unit": 2.64, "status": "image_only"})
        self.assertEqual(decision["selected_route"], "qwen_prior")
        self.assertTrue(decision["cross_route_disagreement"])
        self.assertEqual(decision["scale_m_per_vggt_unit"], 2.95)

    def test_explicit_accepted_floorplan_anchor_has_priority_without_averaging(self):
        decision = choose_metric_route(
            {"accepted_for_metric_fusion": True, "scale_m_per_vggt_unit": 2.8},
            {"scale_m_per_vggt_unit": 3.0}, {"scale_m_per_vggt_unit": 2.6})
        self.assertEqual(decision["selected_route"], "floorplan")
        self.assertEqual(decision["scale_m_per_vggt_unit"], 2.8)
        self.assertTrue(decision["cross_route_disagreement"])

    def test_area_only_floorplan_falls_back_to_qwen_prior(self):
        decision = choose_metric_route(
            {"accepted_for_metric_fusion": False, "status": "area_only_not_identifiable"},
            {"scale_m_per_vggt_unit": 2.9}, {"scale_m_per_vggt_unit": 2.7})
        self.assertEqual(decision["selected_route"], "qwen_prior")
        self.assertAlmostEqual(decision["scale_m_per_vggt_unit"], 2.9)

    def test_no_accepted_scale_route_does_not_emit_a_numeric_scale(self):
        decision = choose_metric_route(
            {"accepted_for_metric_fusion": False}, None, None)
        self.assertIsNone(decision["scale_m_per_vggt_unit"])
        self.assertEqual(decision["status"], "no_accepted_metric_scale_route")


if __name__ == "__main__":
    unittest.main()
