from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

CODE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(CODE))
from export_protocols import export_protocols


class ProtocolTests(unittest.TestCase):
    def test_relative_protocol_removes_metric_scalar_but_preserves_intrinsics(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            obj={"physical_object_id":"R01_desk_01","room_id":"R01","room_type":"office",
                 "name":"desk","category":"desk","center":[2.,4.,6.],"yaw_rad":0.4,
                 "observed_extent":{"L":4.,"W":2.,"H":1.},
                 "dimensions":{"L":{"value":4.,"unit":"m","confidence":.9,"uncertainty":.2},
                               "W":{"value":2.,"unit":"m","confidence":.8,"uncertainty":.1},
                               "H":{"value":1.,"unit":"m","confidence":.7,"uncertainty":.1}},
                 "local_axes":{"L":[1,0,0],"W":[0,1,0],"H":[0,0,1]},
                 "observed_views":3,"geometry_model":"observed_surface_obb"}
            (root/"pred.json").write_text(json.dumps({"objects":[obj],"ground_truth_used":False}),encoding="utf-8")
            (root/"room.json").write_text(json.dumps({"voxel_size":.02,"units":"m"}),encoding="utf-8")
            (root/"cameras.json").write_text(json.dumps({"poses":[{"intrinsics_original_px":[[400,0,200],[0,400,150],[0,0,1]],
                "ext_world_to_camera_room":[[1,0,0,-2],[0,1,0,-4],[0,0,1,-6]],
                "camera_center_room":[2,4,6],"camera_to_world_room":[[1,0,0,2],[0,1,0,4],[0,0,1,6],[0,0,0,1]]}]}),encoding="utf-8")
            (root/"scale.json").write_text(json.dumps({"scale":2.,"metric_labels_enabled":True,
                "scale_source":"joint robust log-depth","confidence":"medium","ground_truth_used":False}),encoding="utf-8")
            np.savez_compressed(root/"cloud.npz",xyz=np.array([[2,4,6]],np.float32),rgb=np.array([[1,2,3]],np.uint8),
                                voxel_point_count=np.array([2]))
            export_protocols(root/"pred.json",root/"room.json",root/"cameras.json",root/"scale.json",
                             root/"cloud.npz",root/"out")
            rel=root/"out"/"protocols"/"vggt_relative_only"
            p=json.loads((rel/"predictions.json").read_text(encoding="utf-8"))["objects"][0]
            c=json.loads((rel/"camera_poses.json").read_text(encoding="utf-8"))["poses"][0]
            with np.load(rel/"room_cloud_relative.npz") as cloud:
                xyz=cloud["xyz"].copy()
            self.assertEqual(p["center"],[1.,2.,3.])
            self.assertAlmostEqual(p["dimensions"]["L"]["value"],2.)
            self.assertEqual(c["intrinsics_original_px"],[[400,0,200],[0,400,150],[0,0,1]])
            self.assertEqual(c["camera_center_room"],[1.,2.,3.])
            self.assertTrue(np.allclose(xyz,[[1,2,3]]))


if __name__=="__main__":unittest.main()
