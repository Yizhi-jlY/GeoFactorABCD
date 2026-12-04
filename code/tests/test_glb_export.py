from __future__ import annotations

import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from export_scene_glb import export


class GlbExportTests(unittest.TestCase):
    def test_glb_contains_colored_points_and_semantic_instance_extras(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cloud = root / "cloud.npz"
            np.savez_compressed(cloud, xyz=np.array([[0,0,0],[1,0,0],[0,1,0]],np.float32),
                                rgb=np.array([[255,0,0],[0,255,0],[0,0,255]],np.uint8))
            predictions = root / "predictions.json"
            obj = {"physical_object_id":"R01_sofa_01","room_id":"R01","name":"sofa",
                   "category":"sofa","center":[0.5,0.5,0.5],"yaw_rad":0.0,
                   "local_axes":{"L":[1,0,0],"W":[0,1,0],"H":[0,0,1]},
                   "observed_extent":{"L":2.0,"W":1.0,"H":1.0},
                   "dimensions":{"L":{"value":None,"unit":"VGGT units"},
                                 "W":{"value":None,"unit":"VGGT units"},
                                 "H":{"value":None,"unit":"VGGT units"}},
                   "scale_source":"VGGT arbitrary units","scale_confidence":"unreliable",
                   "surface_completeness":"partial observed surface","geometry_model":"observed_surface_obb"}
            predictions.write_text(json.dumps({"objects":[obj]}),encoding="utf-8")
            out = root / "scene.glb"
            meta = export(cloud,predictions,out)
            data=out.read_bytes()
            magic,version,total=struct.unpack_from("<4sII",data,0)
            json_len,json_type=struct.unpack_from("<II",data,12)
            gltf=json.loads(data[20:20+json_len].decode("utf-8"))
            self.assertEqual(magic,b"glTF");self.assertEqual(version,2);self.assertEqual(total,len(data))
            self.assertEqual(json_type,0x4E4F534A)
            self.assertEqual(meta["n_point_vertices"],3)
            self.assertEqual(gltf["nodes"][1]["extras"]["physical_object_id"],"R01_sofa_01")
            self.assertEqual(gltf["nodes"][1]["extras"]["surface_completeness"],"partial observed surface")
            self.assertEqual(gltf["meshes"][0]["primitives"][0]["mode"],0)  # glTF POINTS


if __name__ == "__main__":
    unittest.main()
