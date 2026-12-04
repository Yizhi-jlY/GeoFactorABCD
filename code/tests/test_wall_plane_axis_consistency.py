from __future__ import annotations

import sys
import unittest
from pathlib import Path
import json
import struct
import tempfile

import numpy as np

CODE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(CODE))
from metric_scale.v21_cuboid_meter import scale_all_edges
from export_scene_glb import export
from annotate_projected_dimensions import _plane_corners, _plane_edge_axes


class WallPlaneAxisConsistencyTests(unittest.TestCase):
    def test_extent_confidence_and_scope_are_separate_without_changing_length(self):
        obj={"physical_object_id":"R01_cabinet_volume_test","room_id":"R01","name":"cabinet",
             "category":"cabinet","geometry_model":"observed_surface_obb","center":[0.0,0.0,0.0],
             "local_axes":{"L":[1.0,0.0],"W":[0.0,1.0],"H":[0.0,0.0,1.0]},
             "dimensions":{"L":{"observed_extent_relative":.5,"confidence":.98},
                           "W":{"observed_extent_relative":.2,"confidence":.9},
                           "H":{"observed_extent_relative":.3,"confidence":.95}},
             "observed_extent":{"L":.5,"W":.2,"H":.3},"observed_views":8,
             "truncated_observation_fraction":.5,"qwen_full_visibility_fraction":.9,
             "extent_fusion_view_count":{"L":4,"W":4,"H":4},
             "extent_fusion_view_spread95":{"L":[.48,.52],"W":[.18,.22],"H":[.28,.32]}}
        route={"estimated_m_per_unit":2.0,"ci95":None,"route":"test","status":"estimated",
               "confidence":"low","supporting_anchors":["test_anchor"]}
        result=scale_all_edges([obj],route)["objects"][0]
        self.assertAlmostEqual(result["estimated_dimensions_m"]["L"],1.0,delta=1e-12)
        self.assertGreater(result["dimension_confidence"]["L"],.98)
        self.assertLess(result["dimension_scope_confidence"]["L"],.5)
        self.assertAlmostEqual(result["dimension_scope_confidence"]["L"],.475,delta=1e-12)

    def test_legacy_swapped_basis_is_normalized_before_metric_segments(self):
        obj={
            "physical_object_id":"R01_cabinet_bookcase_test",
            "room_id":"R01","room_type":"office","name":"bookcase","category":"cabinet",
            "geometry_model":"wall_plane","center":[0.0,0.0,0.0],
            # Legacy V2.1 bug: L incorrectly points along the vertical basis_u.
            "local_axes":{"L":[0.0,0.0,1.0],"H":[1.0,0.0,0.0]},
            "dimensions":{"L":{"observed_extent_relative":.5,"confidence":.8},
                          "W":{"observed_extent_relative":None,"confidence":0.0},
                          "H":{"observed_extent_relative":2.0,"confidence":.8}},
            "observed_extent":{"L":.5,"W":None,"H":2.0},
            "wall_plane":{"status":"fitted_observed_plane","center":[0.0,0.0,0.0],
                          "normal":[0.0,-1.0,0.0],"basis_u":[0.0,0.0,1.0],
                          "basis_v":[1.0,0.0,0.0],"plane_extents":[2.0,.5]},
        }
        route={"estimated_m_per_unit":1.0,"ci95":None,"route":"test","status":"estimated",
               "confidence":"unverified","supporting_anchors":["test_anchor"]}
        result=scale_all_edges([obj],route)
        mapped=result["objects"][0]
        self.assertEqual(mapped["local_axes"]["L"],[1.0,0.0,0.0])
        self.assertEqual(mapped["local_axes"]["H"],[0.0,0.0,1.0])
        self.assertEqual(mapped["estimated_dimensions_m"],{"L":.5,"W":None,"H":2.0})
        segments={row["axis"]:row for row in mapped["axis_segments_metric"]}
        for axis,expected_vertical in (("L",0.0),("H",1.0)):
            endpoints=np.asarray(segments[axis]["relative_endpoints_vggt_units"],dtype=float)
            delta=endpoints[1]-endpoints[0]
            vertical=abs(float(delta[2]))/float(np.linalg.norm(delta))
            self.assertAlmostEqual(vertical,expected_vertical,delta=1e-12)
        # The source frozen object is treated read-only; only the derived record is normalized.
        self.assertEqual(obj["local_axes"]["L"],[0.0,0.0,1.0])

    def test_wall_plane_glb_colors_horizontal_and_vertical_edges_by_mapped_axis(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            cloud=root/"cloud.npz"
            np.savez_compressed(cloud,xyz=np.array([[0,0,0],[1,0,0]],np.float32),
                                rgb=np.array([[255,0,0],[0,255,0]],np.uint8))
            obj={"physical_object_id":"R01_cabinet_test","room_id":"R01","name":"bookcase",
                 "category":"cabinet","center":[0.0,0.0,0.0],"geometry_model":"wall_plane",
                 "wall_plane":{"status":"fitted_observed_plane","center":[0.0,0.0,0.0],
                               "basis_u":[0.0,0.0,1.0],"basis_v":[1.0,0.0,0.0],
                               "normal":[0.0,-1.0,0.0],"plane_extents":[2.0,.5]},
                 "dimensions":{"L":{"value":.5,"unit":"VGGT units"},
                               "W":{"value":None,"unit":"VGGT units"},
                               "H":{"value":2.0,"unit":"VGGT units"}},
                 "local_axes":{"L":[0.0,0.0,1.0],"H":[1.0,0.0,0.0]},
                 "observed_extent":{"L":.5,"W":None,"H":2.0}}
            predictions=root/"predictions.json"
            predictions.write_text(json.dumps({"objects":[obj]}),encoding="utf-8")
            out=root/"scene.glb"
            export(cloud,predictions,out)
            data=out.read_bytes()
            json_len,json_type=struct.unpack_from("<II",data,12)
            self.assertEqual(json_type,0x4E4F534A)
            gltf=json.loads(data[20:20+json_len].decode("utf-8"))
            primitive_rows=gltf["meshes"][-1]["primitives"]
            binary_offset=20+json_len+8
            binary_chunk=data[binary_offset:]
            index_rows=[]
            for primitive in primitive_rows:
                accessor=gltf["accessors"][primitive["indices"]]
                view=gltf["bufferViews"][accessor["bufferView"]]
                start=view.get("byteOffset",0)+accessor.get("byteOffset",0)
                index_rows.append(list(struct.unpack_from("<"+"H"*accessor["count"],binary_chunk,start)))
            # basis_u is vertical, so H follows u and L follows v in [u-,v-], [u+,v-], ... order.
            self.assertEqual(index_rows,[[0,2,1,3],[0,1,2,3]])

    def test_projected_overlay_uses_vertical_basis_for_height_axis(self):
        obj={"geometry_model":"wall_plane","wall_plane":
             {"status":"fitted_observed_plane","center":[0.0,0.0,0.0],
              "basis_u":[0.0,0.0,-1.0],"basis_v":[1.0,0.0,0.0],
              "normal":[0.0,-1.0,0.0],"plane_extents":[2.0,.5]}}
        corners,_=_plane_corners(obj)
        edge_pairs,_=_plane_edge_axes(obj,scale_reliable=False)
        for axis,expected_vertical in (("L",0.0),("H",1.0)):
            a,b=edge_pairs[axis][0]
            delta=corners[b]-corners[a]
            vertical=abs(float(delta[2]))/float(np.linalg.norm(delta))
            self.assertAlmostEqual(vertical,expected_vertical,delta=1e-12)


if __name__=="__main__":
    unittest.main()
