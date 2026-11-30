"""Contract tests for checkpoint-level recovery of long experiment sweeps."""
import json
import tempfile
import unittest
from pathlib import Path

from geofactor.checkpoint import (CheckpointSpecMismatch, RunCheckpoint,
                                  item_key, spec_fingerprint)


class TestCheckpoint(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "ckpt"
        self.spec = {"dataset": "ds", "config": "p1_cover.json",
                     "methods": ["A", "B"], "split": "test", "limit": 0}

    def tearDown(self):
        self.tmp.cleanup()

    def test_roundtrip_and_spec_fingerprint_is_stable(self):
        self.assertEqual(spec_fingerprint(self.spec), spec_fingerprint(dict(self.spec)))
        ck = RunCheckpoint(self.root, self.spec)
        keys = [item_key("A", "test", s) for s in (1, 2, 3)]
        for i, k in enumerate(keys):
            ck.record(k, {"scene": i, "metrics": {"mape": 0.1 * i}, "pred": []})
        self.assertEqual(ck.done_count(), 3)

        reopened = RunCheckpoint(self.root, self.spec)
        self.assertEqual(reopened.done_count(), 3)
        self.assertEqual(reopened.corrupt_lines, 0)
        self.assertTrue(all(reopened.is_done(k) for k in keys))
        self.assertEqual(reopened.get_row(keys[2])["metrics"]["mape"], 0.2)
        self.assertEqual(reopened.state()["fingerprint"], reopened.fingerprint)
        self.assertEqual(reopened.state()["n_items"], 3)

    def test_different_spec_is_refused_not_merged(self):
        RunCheckpoint(self.root, self.spec).record(
            item_key("A", "test", 1), {"scene": 1, "metrics": {}})
        other = dict(self.spec, split="val")
        with self.assertRaises(CheckpointSpecMismatch):
            RunCheckpoint(self.root, other)
        # the original spec can still be opened
        self.assertEqual(RunCheckpoint(self.root, self.spec).done_count(), 1)

    def test_truncated_tail_is_ignored_and_reported(self):
        ck = RunCheckpoint(self.root, self.spec)
        ck.record(item_key("A", "test", 1), {"scene": 1, "metrics": {"mape": 0.1}})
        # simulate a process killed in the middle of the next append
        with ck.log_path.open("a", encoding="utf8") as f:
            f.write('{"key": "A|test|2", "row": {"sce')
        reopened = RunCheckpoint(self.root, self.spec)
        self.assertEqual(reopened.corrupt_lines, 1)
        self.assertEqual(reopened.done_count(), 1)
        self.assertTrue(reopened.is_done(item_key("A", "test", 1)))
        self.assertFalse(reopened.is_done(item_key("A", "test", 2)))
        self.assertEqual(reopened.state()["corrupt_lines_on_load"], 1)
        # resuming the missing key must work
        reopened.record(item_key("A", "test", 2), {"scene": 2, "metrics": {"mape": 0.2}})
        self.assertEqual(RunCheckpoint(self.root, self.spec).done_count(), 2)

    def test_failed_rows_are_checkpointed_and_counted(self):
        ck = RunCheckpoint(self.root, self.spec)
        ck.record(item_key("A", "test", 1), {"scene": 1, "error": "ValueError: boom"})
        ck.record(item_key("A", "test", 2), {"scene": 2, "metrics": {"mape": 0.3}})
        st = ck.state()
        self.assertEqual(st["n_items"], 2)
        self.assertEqual(st["n_failed"], 1)
        self.assertTrue(ck.is_done(item_key("A", "test", 1)),
                        "a deterministic failure must not be retried forever")
        self.assertIn("error", ck.get_row(item_key("A", "test", 1)))

    def test_duplicate_key_overwrites_and_state_is_atomic(self):
        ck = RunCheckpoint(self.root, self.spec)
        k = item_key("B", "test", 7)
        ck.record(k, {"scene": 7, "metrics": {"mape": 0.9}})
        ck.record(k, {"scene": 7, "metrics": {"mape": 0.4}})
        self.assertEqual(ck.get_row(k)["metrics"]["mape"], 0.4)
        self.assertEqual(RunCheckpoint(self.root, self.spec).done_count(), 1)
        self.assertEqual(RunCheckpoint(self.root, self.spec).get_row(k)["metrics"]["mape"], 0.4)
        # last-write-wins keeps the last occurrence in the append-only log
        lines = [json.loads(x) for x in ck.log_path.read_text(encoding="utf8").splitlines() if x.strip()]
        self.assertEqual(len(lines), 2)
        self.assertEqual([r["key"] for r in lines], [k, k])
        self.assertFalse(list(self.root.glob("*.tmp")), "atomic state write must not leave tmp files")


if __name__ == "__main__":
    unittest.main()
