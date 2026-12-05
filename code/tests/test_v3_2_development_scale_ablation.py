import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "v3_2"))
for _module_name in ("all_object_error_review", "development_scale_ablation", "development_geometry_scale_fit", "floorplan_metric_scale", "mapanything_metric_scale", "metric_scale_workflow", "qwen_prior_metric_scale", "metric_dimensions"):
    sys.modules.pop(_module_name, None)
from development_scale_ablation import _fit_macro_mape, _item_mapes
from development_geometry_scale_fit import _fit_minimax_object_mape


class DevelopmentScaleAblationTests(unittest.TestCase):
    def test_macro_mape_fit_recovers_one_shared_scale(self):
        items = [
            {"physical_object_id": "a", "axes": [
                {"relative_extent_vggt_units": .2, "ground_truth_m": .5},
                {"relative_extent_vggt_units": .4, "ground_truth_m": 1.0}]},
            {"physical_object_id": "b", "axes": [
                {"relative_extent_vggt_units": .3, "ground_truth_m": .75},
                {"relative_extent_vggt_units": .1, "ground_truth_m": .25}]},
        ]
        scale = _fit_macro_mape(items)
        self.assertAlmostEqual(scale, 2.5, places=5)
        object_mape, axis_mape, _ = _item_mapes(items, scale)
        self.assertAlmostEqual(object_mape, 0.0, places=7)
        self.assertAlmostEqual(axis_mape, 0.0, places=7)

    def test_object_macro_weights_items_equally(self):
        items = [
            {"physical_object_id": "a", "axes": [
                {"relative_extent_vggt_units": .5, "ground_truth_m": 1.0}]},
            {"physical_object_id": "b", "axes": [
                {"relative_extent_vggt_units": .5, "ground_truth_m": .5},
                {"relative_extent_vggt_units": .5, "ground_truth_m": .5},
                {"relative_extent_vggt_units": .5, "ground_truth_m": .5}]},
        ]
        object_macro, axis_macro, _ = _item_mapes(items, 2.0)
        self.assertAlmostEqual(object_macro, 50.0)
        self.assertAlmostEqual(axis_macro, 75.0)

    def test_minimax_scale_balances_worst_object_errors(self):
        items = [
            {"physical_object_id": "a", "axes": [
                {"relative_extent_vggt_units": .5, "ground_truth_m": 1.0}]},
            {"physical_object_id": "b", "axes": [
                {"relative_extent_vggt_units": .5, "ground_truth_m": 1.2}]},
        ]
        scale = _fit_minimax_object_mape(items)
        object_macro, _, rows = _item_mapes(items, scale)
        self.assertAlmostEqual(scale, 2.1818, places=3)
        self.assertLess(abs(rows[0]["MAPE_percent"] - rows[1]["MAPE_percent"]), .2)
        self.assertAlmostEqual(object_macro, max(row["MAPE_percent"] for row in rows), delta=.2)


if __name__ == "__main__":
    unittest.main()
