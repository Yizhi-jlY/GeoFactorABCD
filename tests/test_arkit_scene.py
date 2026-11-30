"""Contract tests: real ARKitScenes scene builder keeps GT out of initialisation."""
import json
import math
import unittest
from pathlib import Path

from geofactor.data import arkitscenes


SCENE = Path(__file__).resolve().parents[1] / "results/S6_arkit_real/abc_chair/scene.json"


class TestArkitSceneGTSeparation(unittest.TestCase):
    def test_scene_exists_and_wellformed(self):
        if not SCENE.exists():
            self.skipTest("real scene not built in this checkout")
        d = json.loads(SCENE.read_text(encoding="utf8"))
        self.assertEqual(d["level"] if "level" in d else d["provenance"]["level"], "M")
        self.assertEqual(len(d["objects"]), len(d["gt"]))
        self.assertGreater(len(d["views"]), 0)
        self.assertTrue(any(f["kind"] == "points" for f in d["factors"]))
        self.assertTrue(any(f["kind"] == "camera" for f in d["factors"]))

    def test_gt_size_not_in_q0(self):
        """q0 sizes (exp of log-size) must NOT equal GT sizes (would be a leak)."""
        d = json.loads(SCENE.read_text(encoding="utf8"))
        gt = {g["id"]: sorted(g["size_m"]) for g in d["gt"]}
        for o in d["objects"]:
            qsize = sorted(math.exp(x) for x in o["q"][3:6])
            g = gt[o["id"]]
            # exact copy would be all within 1e-6; require at least one axis differs by >1mm
            self.assertTrue(any(abs(a - b) > 1e-3 for a, b in zip(qsize, g)),
                            f"{o['id']} q0 appears copied from GT")

    def test_guard_view_held_out(self):
        d = json.loads(SCENE.read_text(encoding="utf8"))
        roles = {f["role"] for f in d["factors"] if f["kind"] == "points"}
        self.assertIn("guard", roles, "C requires a held-out guard observation")

    def test_provenance_declares_oracle_localization(self):
        d = json.loads(SCENE.read_text(encoding="utf8"))
        p = d["provenance"]
        self.assertTrue(p["oracle_localization"])
        self.assertFalse(p["gt_size_leaked_to_init"])


if __name__ == "__main__":
    unittest.main()
