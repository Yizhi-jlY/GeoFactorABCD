"""Contract tests for the Level-V MindCube reader (mindcube-1.0)."""
import unittest

from geofactor.data import mindcube


class TestMindCubeContract(unittest.TestCase):
    def test_level_V_not_M(self):
        self.assertEqual(mindcube.LEVEL, "V")
        self.assertNotEqual(mindcube.LEVEL, "M")

    def test_choices_extraction(self):
        q = "Where is X? A. TV B. Sofa C. Table D. Window"
        self.assertEqual(mindcube._choices_from_question(q),
                         [("A", "TV"), ("B", "Sofa"), ("C", "Table"), ("D", "Window")])

    def test_parse_answer(self):
        self.assertEqual(mindcube.parse_model_answer("C"), "C")
        self.assertEqual(mindcube.parse_model_answer("(B)"), "B")
        self.assertEqual(mindcube.parse_model_answer("The answer is D."), "D")
        self.assertIsNone(mindcube.parse_model_answer("nothing"))
        self.assertIsNone(mindcube.parse_model_answer(None))

    def test_score_unparsed_counted_wrong(self):
        class It:
            gt_answer = "A"
        preds = [(It(), "A"), (It(), None), (It(), "B")]
        s = mindcube.score(preds)
        self.assertEqual(s["n"], 3)
        self.assertEqual(s["n_parsed"], 2)
        self.assertAlmostEqual(s["accuracy"], 1 / 3)
        self.assertAlmostEqual(s["random_baseline"], 0.25)

    def test_audit_declares_no_metric_gt(self):
        a = mindcube.audit([])
        self.assertFalse(a["has_metric_size_gt_m"])
        self.assertEqual(a["level"], "V")
        self.assertTrue(a["fabricated_gt"] is False)


if __name__ == "__main__":
    unittest.main()
