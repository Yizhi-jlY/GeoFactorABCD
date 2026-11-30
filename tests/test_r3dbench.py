"""Contract tests for the Level-M R3D-Bench data reader (real metric GT)."""
import unittest
from types import SimpleNamespace

from geofactor.data import r3dbench


def _qa(gt="0.582", typ="float", metric="percentage_error", unit="meters"):
    return SimpleNamespace(
        annotation_id="a", sequence_id="s", question_type="how_much_taller",
        question_text="q", gt_answer=gt, gt_answer_type=typ,
        eval_mode="deterministic", eval_metric=metric, gt_answer_unit=unit,
        gt_computation_method=None,
        referenced_objects=[{"object_position": 0, "canonical_name": "bowl"}],
        timestamp_ns_start=0, timestamp_ns_end=1,
    )


class TestR3DBenchContract(unittest.TestCase):
    def test_level_M_not_V(self):
        self.assertEqual(r3dbench.LEVEL, "M")
        self.assertNotEqual(r3dbench.LEVEL, "V")

    def test_numeric_gt_and_percentage_error(self):
        q = _qa("0.582")
        self.assertAlmostEqual(r3dbench.numeric_gt(q), 0.582)
        self.assertAlmostEqual(r3dbench.percentage_error(0.60, q),
                               abs(0.60 - 0.582) / 0.582, places=8)

    def test_categorical_gt_has_no_numeric_gt(self):
        q = _qa(gt="big screen TV", typ="str", metric="accuracy", unit=None)
        self.assertIsNone(r3dbench.numeric_gt(q))
        self.assertIsNone(r3dbench.percentage_error(0.5, q))

    def test_zero_gt_does_not_divide(self):
        q = _qa("0")
        self.assertIsNone(r3dbench.percentage_error(1.0, q))

    def test_audit_declares_real_gt_and_frame_dependency(self):
        a = r3dbench.audit([_qa(), _qa(gt="TV", typ="str", metric="accuracy", unit=None)])
        self.assertEqual(a["level"], "M")
        self.assertTrue(a["gt_is_real"])
        self.assertFalse(a["fabricated_gt"])
        self.assertTrue(a["has_metric_size_gt_m"])
        self.assertFalse(a["has_rgb_frames"])
        self.assertEqual(a["by_eval_metric"]["percentage_error"], 1)
        self.assertEqual(a["by_eval_metric"]["accuracy"], 1)


if __name__ == "__main__":
    unittest.main()
