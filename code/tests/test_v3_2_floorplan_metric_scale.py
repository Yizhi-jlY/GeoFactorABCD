import unittest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "v3_2"))
for _module_name in ("all_object_error_review", "development_scale_ablation", "development_geometry_scale_fit", "floorplan_metric_scale", "mapanything_metric_scale", "metric_scale_workflow", "qwen_prior_metric_scale", "metric_dimensions"):
    sys.modules.pop(_module_name, None)
from floorplan_metric_scale import solve_floorplan_metric_scale


class FloorplanMetricScaleTests(unittest.TestCase):
    def setUp(self):
        self.room = {"completeness_status": "complete_wall_to_wall",
            "horizontal_spans_vggt_units": {
                "X": {"value_vggt_units": 4.0, "status": "complete_wall_to_wall"},
                "Y": {"value_vggt_units": 2.5, "status": "complete_wall_to_wall"}}}

    def test_one_explicit_long_dimension_uses_long_complete_3d_span(self):
        anchors = {"room_anchor_candidates": [{"anchor_id": "A", "dimension_value_m": 4.8,
            "room_axis": "long_axis", "label_text": "4.8 m"}]}
        route = solve_floorplan_metric_scale(anchors, self.room)
        self.assertTrue(route["accepted_for_metric_fusion"])
        self.assertAlmostEqual(route["scale_m_per_vggt_unit"], 1.2)
        self.assertTrue(route["room_dimensions_excluded_from_independent_accuracy_evaluation"])

    def test_floorplan_axis_swap_is_resolved_by_relative_room_spans(self):
        room = {"completeness_status": "complete_wall_to_wall",
            "horizontal_spans_vggt_units": {
                "X": {"value_vggt_units": 2.5, "status": "complete_wall_to_wall"},
                "Y": {"value_vggt_units": 4.0, "status": "complete_wall_to_wall"}}}
        anchors = {"room_anchor_candidates": [{"anchor_id": "A", "dimension_value_m": 4.8,
            "room_axis": "long_axis", "label_text": "4.8 m"}]}
        route = solve_floorplan_metric_scale(anchors, room)
        self.assertTrue(route["accepted_for_metric_fusion"])
        self.assertEqual(route["axis_mapping"], {"X": "short_axis", "Y": "long_axis"})
        self.assertAlmostEqual(route["scale_m_per_vggt_unit"], 1.2)

    def test_area_only_or_partial_room_spans_do_not_emit_a_scale(self):
        area_only = solve_floorplan_metric_scale({"room_anchor_candidates": [], "area_only_value_m2": 15.0},
            self.room)
        self.assertEqual(area_only["status"], "area_only_not_identifiable")
        partial = solve_floorplan_metric_scale({"room_anchor_candidates": [{"anchor_id": "A",
            "dimension_value_m": 4.8, "room_axis": "long_axis"}]},
            {**self.room, "completeness_status": "partial_extent"})
        self.assertIsNone(partial["scale_m_per_vggt_unit"])
        self.assertFalse(partial["accepted_for_metric_fusion"])

    def test_conflicting_explicit_anchors_are_not_forced_into_a_scale(self):
        anchors = {"room_anchor_candidates": [
            {"anchor_id": "A", "dimension_value_m": 5.6, "room_axis": "long_axis"},
            {"anchor_id": "B", "dimension_value_m": 2.0, "room_axis": "short_axis"}]}
        route = solve_floorplan_metric_scale(anchors, self.room)
        self.assertEqual(route["status"], "anchor_conflict")
        self.assertIsNone(route["scale_m_per_vggt_unit"])


if __name__ == "__main__":
    unittest.main()
