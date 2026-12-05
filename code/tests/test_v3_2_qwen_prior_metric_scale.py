import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "v3_2"))
for _module_name in ("all_object_error_review", "development_scale_ablation", "development_geometry_scale_fit", "floorplan_metric_scale", "mapanything_metric_scale", "metric_scale_workflow", "qwen_prior_metric_scale", "metric_dimensions"):
    sys.modules.pop(_module_name, None)
from qwen_prior_metric_scale import _fit_scale


class QwenPriorMetricScaleTests(unittest.TestCase):
    def test_one_shared_scale_uses_qwen_category_priors_without_ground_truth(self):
        priors = {
            "desk": {"L_log_mu": math.log(.5), "W_log_mu": math.log(.25), "H_log_mu": math.log(.75),
                "L_log_sigma": .2, "W_log_sigma": .2, "H_log_sigma": .2},
            "sofa": {"L_log_mu": math.log(1.0), "W_log_mu": math.log(.4), "H_log_mu": math.log(.35),
                "L_log_sigma": .2, "W_log_sigma": .2, "H_log_sigma": .2},
        }
        rows = [
            {"physical_object_id": "desk1", "category": "desk", "weight": 1.0,
                "extents": {"L": .2, "W": .1, "H": .3}, "prior": priors["desk"]},
            {"physical_object_id": "sofa1", "category": "sofa", "weight": 1.0,
                "extents": {"L": .4, "W": .16, "H": .14}, "prior": priors["sofa"]},
        ]
        scale, swaps, cost = _fit_scale(rows)
        self.assertAlmostEqual(scale, 2.5, places=3)
        self.assertEqual(swaps, {"desk1": "direct", "sofa1": "direct"})
        self.assertLess(cost, 1e-6)


if __name__ == "__main__":
    unittest.main()
