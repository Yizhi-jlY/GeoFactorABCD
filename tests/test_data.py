"""Adapter contracts: ARKitScenes annotation parsing and pose conversion (synthetic fixtures)."""
import json, tempfile, unittest
from pathlib import Path
import numpy as np
from geofactor.data import arkitscenes as ar
from geofactor.geometry import cuboid


class TestArkitscenes(unittest.TestCase):
    def test_q_from_world_corners_roundtrip(self):
        q = np.r_[[0.4, -0.2, 0.9], np.log([1.5, 0.7, 0.9]), 0.35]
        pts = cuboid(q)
        est = ar.q_from_world_corners(pts)
        np.testing.assert_allclose(np.exp(est[3:6]), np.exp(q[3:6]), rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(est[:3], q[:3], atol=1e-6)

    def test_degenerate_box_rejected(self):
        with self.assertRaises(ValueError):
            ar.q_from_world_corners(np.zeros((8, 3)))

    def test_annotation_csv_contract(self):
        header = ["video_id", "frame", "label", "object_id"] + \
                 [f"world_corners_{ax}{i}" for i in range(8) for ax in ("x", "y", "z")]
        q = np.r_[[0.0, 0.0, 0.5], np.log([1.0, 0.6, 1.0]), 0.0]
        row = ["v1", "42", "chair", "o9"] + cuboid(q).reshape(-1).tolist()
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "ann.csv"
            path.write_text(",".join(header) + "\n" + ",".join(map(str, row)) + "\n")
            rows = ar.load_annotations(path)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["label"], "chair")
        np.testing.assert_allclose(np.exp(ar.q_from_world_corners(rows[0]["corners"])[3:6]),
                                   np.exp(q[3:6]), rtol=1e-6)

    def test_trajectory_pose(self):
        pose = ar.quaternion_to_pose([1.0, 2.0, 3.0], [0.0, 0.0, 0.0, 1.0])
        np.testing.assert_allclose(pose[:3], [1, 2, 3])
        np.testing.assert_allclose(pose[3:], [0, 0, 0], atol=1e-9)


if __name__ == "__main__":
    unittest.main()
