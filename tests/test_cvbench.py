"""Contract tests for the Level-V (CV-Bench) unified evaluation entry."""
import json
import tempfile
import unittest
from pathlib import Path

from geofactor.data import cvbench


def _write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf8")


def _row(task, n, answer, filename, split="2D", target_size=None):
    choices = [str(i) for i in range(n)]
    return {"type": split, "task": task, "question": f"q {filename}",
            "choices": choices, "answer": answer, "prompt": "p (A) 0 (B) 1",
            "filename": filename, "source": "ADE20K", "source_dataset": "ADE20K Val",
            "target_class": None, "target_size": target_size, "bbox": None}


class TestCVBenchContract(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        rows = [_row("Count", 4, "(C)", "img/2D/count/a.png") for _ in range(5)]
        rows += [_row("Relation", 2, "(A)", f"img/2D/rel/{i}.png") for i in range(4)]
        rows += [_row("Count", 4, "(A)", "img/2D/count/coco.png", target_size=283.0)]
        _write(self.root / "test_2d.jsonl", rows)
        _write(self.root / "test_3d.jsonl",
               [_row("Depth", 2, "(B)", f"img/3D/depth/{i}.jpg", split="3D") for i in range(2)])
        self.items = cvbench.load_items(self.root)

    def tearDown(self):
        self.tmp.cleanup()

    def test_no_metric_ground_truth_is_declared(self):
        self.assertEqual(len(self.items), 12)
        self.assertTrue(all(not it.has_metric_size_gt_m for it in self.items))
        px = [it.target_size_px for it in self.items if it.target_size_px is not None]
        self.assertEqual(px, [283.0], "target_size is a pixel area, never a metric GT")
        self.assertEqual(self.items[0].answer_letter, "C")
        self.assertEqual(self.items[0].answer_text, "2")
        self.assertEqual(cvbench.LEVEL, "V")

    def test_stratified_subset_is_deterministic_and_shared(self):
        a = [it.uid for _, it in cvbench.stratified_subset(self.items, 2, seed=7)]
        b = [it.uid for _, it in cvbench.stratified_subset(self.items, 2, seed=7)]
        self.assertEqual(a, b)
        self.assertEqual(len(a), 6)  # 3 task groups x 2

    def test_answer_extraction_is_single_authoritative(self):
        self.assertEqual(cvbench.parse_model_answer({"answer": "(C)"}, 4), "C")
        self.assertEqual(cvbench.parse_model_answer("B", 4), "B")
        self.assertIsNone(cvbench.parse_model_answer("nothing", 4))
        self.assertIsNone(cvbench.parse_model_answer({"answer": "E"}, 2))

    def test_scoring_counts_unparsed_as_wrong(self):
        records = [
            {"split": "2D", "task": "Count", "correct": True, "pred_letter": "A", "choices": ["0", "1"]},
            {"split": "2D", "task": "Count", "correct": False, "pred_letter": None, "choices": ["0", "1"]},
        ]
        s = cvbench.score(records)
        self.assertAlmostEqual(s["accuracy"], 0.5)
        self.assertEqual(s["n_parsed"], 1)
        self.assertAlmostEqual(s["random_baseline"], 0.5)
        self.assertFalse(s["has_metric_size_gt_m"])
        self.assertTrue(s["target_size_is_pixel_area"])

    def test_missing_image_is_a_hard_blocker(self):
        with self.assertRaises(FileNotFoundError) as ctx:
            cvbench.image_path(self.root, self.items[0])
        self.assertIn("BLOCKED", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
