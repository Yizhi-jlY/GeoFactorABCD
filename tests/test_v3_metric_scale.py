from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

from PIL import Image

REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO/"code"))

from model_workers.scene_relation_qwen_worker import _review_metric_scale
from metric_scale.v21_cuboid_meter import scale_all_edges
from v3_rl.floorplan_evidence import normalize_room_anchor_candidates
from v3_rl.build_scale_evidence_request import build_request
from v3_rl.metric_fusion import fuse_scale_evidence
from v3_rl.run_metric_scale import run as run_metric_scale
import v3_rl.run_metric_scale as metric_scale_module


def _object(oid="desk",category="desk",visibility="full"):
    return {"physical_object_id":oid,"category":category,"visibility_state":visibility,
        "dimensions":{
            "L":{"observed_extent_relative":2.0,"confidence":0.9},
            "W":{"observed_extent_relative":1.0,"confidence":0.8},
            "H":{"observed_extent_relative":1.5,"confidence":0.8}},
        "observed_extent":{"L":2.0,"W":1.0,"H":1.5}}


def _priors(scale=0.5):
    return {"schema_version":"1.0","split":"train","office_measurements_used":False,
        "priors":{"desk":{"L_log_mu":math.log(2.0*scale),"W_log_mu":math.log(1.0*scale),
            "H_log_mu":math.log(1.5*scale),"L_log_sigma":0.08,"W_log_sigma":0.08,
            "H_log_sigma":0.08,"sample_count_physical_objects":12,"source":"public train"}}}


class FloorplanEvidenceTests(unittest.TestCase):
    def test_builder_joins_unique_vggt_objects_with_public_priors_and_room_inputs(self):
        plan=Path("/tmp/synthetic_plan.png")
        prediction={"objects":[_object(),_object(oid="desk"),_object(oid="desk2",visibility="partial")]}
        # Two repeated records with the same physical ID collapse to one evidence row.
        prediction["objects"][1]["physical_object_id"]="desk"
        priors={"split":"train","priors":{"desk":_priors()["priors"]["desk"]}}
        config={"room_anchors":{"dimensions":{"room_length":{"value_m":4.77,"measurement_uncertainty_m":0.02},
            "room_width":{"value_m":3.05,"measurement_uncertainty_m":0.02}}}}
        request=build_request(prediction,priors,config,plan)
        self.assertEqual(len(request["objects"]),2)
        self.assertEqual({x["room_axis"] for x in request["room_anchor_candidates"]},{"long_axis","short_axis"})
        self.assertIn("desk",request["public_prior_categories"])
        self.assertEqual(request["floorplan_image_path"],str(plan.resolve()))
        self.assertFalse(request["data_provenance"]["office_furniture_measurements_loaded"])

    def test_explicit_units_and_axes_are_normalized(self):
        rows=[{"anchor_id":"A","value":477,"unit":"cm","room_axis":"long_axis","confidence":0.96},
              {"anchor_id":"B","dimension_value_m":3.05,"room_axis":"short_axis","confidence":0.98}]
        result=normalize_room_anchor_candidates(rows,None,0.75)
        self.assertEqual(len(result),2)
        self.assertAlmostEqual(result[0]["dimension_value_m"],4.77,places=6)
        self.assertAlmostEqual(result[1]["dimension_value_m"],3.05,places=6)

    def test_area_only_or_uncertain_plan_is_not_a_scale_anchor(self):
        rows=[{"anchor_id":"area","value":12,"unit":"m2","room_axis":"long_axis","confidence":0.99},
              {"anchor_id":"low","value":4.2,"unit":"m","room_axis":"long_axis","confidence":0.4}]
        self.assertEqual(normalize_room_anchor_candidates(rows,None,0.75),[])

    def test_same_axis_conflicting_plan_labels_are_rejected(self):
        rows=[{"anchor_id":"A","value":4.0,"unit":"m","room_axis":"long_axis","confidence":0.9},
              {"anchor_id":"B","value":5.0,"unit":"m","room_axis":"long_axis","confidence":0.99}]
        self.assertEqual(normalize_room_anchor_candidates(rows,None,0.75),[])

    def test_qwen_looks_at_plan_image_and_selects_furniture_evidence(self):
        class FakeQwen:
            def __init__(self):self.calls=[]
            def ask_json(self,prompt,images=None):
                self.calls.append((prompt,images))
                if len(self.calls)==1:
                    return {"room_anchor_candidates":[{"anchor_id":"plan_long","label_text":"477 cm",
                        "value":477,"unit":"cm","room_axis":"long_axis","confidence":0.97,
                        "dimension_line_evidence":"dimension line follows the long room walls"}],
                        "axis_mapping":{},"rationale":"explicit plan label"}
                return {"scale_source":"furniture_prior","supporting_object_ids":["desk"],
                    "category_by_object":{"desk":"desk"},"rationale":"visible unique desk with a public prior"}
        with tempfile.TemporaryDirectory() as tmp:
            image_path=Path(tmp)/"plan.png";Image.new("RGB",(160,120),"white").save(image_path)
            request={"floorplan_image_path":str(image_path),"minimum_anchor_confidence":0.75,
                "room_geometry_axes":{"long_axis":"x","short_axis":"y"},
                "objects":[{**_object(),"prior_distribution":{"sample_count":12,"source":"public train"}}]}
            qwen=FakeQwen();result=_review_metric_scale(qwen,request)
        self.assertEqual(len(qwen.calls),2)
        self.assertIsNotNone(qwen.calls[0][1])
        self.assertEqual(result["scale_source"],"room_anchor_and_furniture_prior")
        self.assertAlmostEqual(result["room_anchor_candidates"][0]["dimension_value_m"],4.77,places=6)
        self.assertEqual(result["supporting_object_ids"],["desk"])
        self.assertNotIn("scale_m_per_vggt_unit",result)


class MetricFusionTests(unittest.TestCase):
    def test_consistent_room_and_furniture_routes_share_one_scale(self):
        room={"scale_m_per_vggt_unit":0.5,"scale_ci95":[0.48,0.52],"confidence":"high","status":"complete"}
        prior={"scale_m_per_vggt_unit":0.51,"scale_ci95":[0.49,0.53],"confidence":"medium","status":"prior_supported"}
        result=fuse_scale_evidence(room,prior)
        self.assertEqual(result["status"],"approximate_estimate_fused")
        self.assertTrue(result["fusion_applied"])
        self.assertAlmostEqual(result["scale_m_per_vggt_unit"],0.505,delta=0.02)
        self.assertEqual(set(result["fusion_weights"]),{"room_anchor","public_furniture_prior"})

    def test_disagreeing_routes_abstain_instead_of_forced_average(self):
        room={"scale_m_per_vggt_unit":0.5,"scale_ci95":[0.49,0.51],"confidence":"high","status":"complete"}
        prior={"scale_m_per_vggt_unit":0.8,"scale_ci95":[0.78,0.82],"confidence":"medium","status":"prior_supported"}
        result=fuse_scale_evidence(room,prior)
        self.assertEqual(result["status"],"scale_conflict_require_review")
        self.assertIsNone(result["scale_m_per_vggt_unit"])

    def test_partial_room_route_gets_lower_fusion_weight(self):
        room={"scale_m_per_vggt_unit":0.5,"scale_ci95":[0.45,0.55],"confidence":"low",
              "status":"partial_extent","surface_completeness":"partial_extent"}
        prior={"scale_m_per_vggt_unit":0.51,"scale_ci95":[0.48,0.54],"confidence":"medium","status":"prior"}
        result=fuse_scale_evidence(room,prior)
        self.assertEqual(result["status"],"approximate_estimate_fused")
        self.assertLess(result["fusion_weights"]["room_anchor"],result["fusion_weights"]["public_furniture_prior"])

    def test_no_scale_evidence_returns_relative_only(self):
        result=fuse_scale_evidence(None,None)
        self.assertEqual(result["status"],"relative_only_not_identifiable")
        self.assertIsNone(result["scale_m_per_vggt_unit"])


class MetricScaleIntegrationTests(unittest.TestCase):
    def test_room_and_prior_fusion_applies_one_scale_to_every_object_and_freezes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);pred=root/"predictions.json";anchor=root/"anchor.yaml";route=root/"room_route.json"
            qwen=root/"qwen_evidence.json";priors=root/"priors.json";out=root/"out"
            pred.write_text(json.dumps({"room_id":"synthetic","objects":[_object()]})+"\n")
            anchor.write_text("room_anchors:\n  enabled: true\n  dimensions:\n    room_length:\n      value_m: null\n      axis: x\n    room_width:\n      value_m: null\n      axis: y\n")
            route.write_text(json.dumps({"status":"estimated_from_room_length_wall_pairs",
                "estimated_m_per_unit":0.5,"ci95":[0.48,0.52],"confidence":"high",
                "room_length_input_m":4.0,"supporting_anchors":[{"anchor_id":"length"}]})+"\n")
            qwen.write_text(json.dumps({"scale_source":"room_anchor_and_furniture_prior",
                "room_anchor_candidates":[{"anchor_id":"length","room_axis":"long_axis","dimension_value_m":4.0,"confidence":0.98}],
                "supporting_object_ids":["desk"],"category_by_object":{"desk":"desk"},"rationale":"synthetic"})+"\n")
            priors.write_text(json.dumps(_priors())+"\n")
            args=Namespace(predictions=pred,out=out,room_anchor_config=anchor,room_scale_route=route,
                v21_root=None,room_wall_config=None,room_length_config=None,v22_source=None,
                qwen_scale_evidence=qwen,furniture_priors=priors,bootstrap=40,seed=7,
                min_objects=1,min_categories=1,conflict_floor_relative=0.20)
            result=run_metric_scale(args)
            metric=json.loads((out/"predictions_metric.json").read_text())
            frozen=json.loads((out/"V3_METRIC_PREDICTIONS_FROZEN.json").read_text())
        self.assertEqual(result["route_family"],"room_anchor+furniture_prior")
        self.assertAlmostEqual(metric["scale_m_per_vggt_unit"],0.5,delta=0.03)
        dims=metric["objects"][0]["estimated_dimensions_m"]
        self.assertAlmostEqual(dims["L"],2.0*metric["scale_m_per_vggt_unit"],places=7)
        self.assertAlmostEqual(dims["W"],1.0*metric["scale_m_per_vggt_unit"],places=7)
        self.assertAlmostEqual(dims["H"],1.5*metric["scale_m_per_vggt_unit"],places=7)
        self.assertEqual(frozen["freeze_schema"],"GeoFactor OfficeBlind V3 fused metric scale candidate v1")

    def test_length_only_width_only_and_both_routes_apply_the_same_scale(self):
        cases=[({"room_length":4.0},"room_length"),({"room_width":3.0},"room_width"),
               ({"room_length":4.0,"room_width":3.0},"both")]
        for index,(dimensions,route_name) in enumerate(cases):
            with self.subTest(route=route_name), tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);pred=root/"predictions.json";anchor=root/"anchor.yaml";route=root/"route.json";out=root/"out"
                pred.write_text(json.dumps({"objects":[_object()]})+"\n")
                lines=["room_anchors:","  enabled: true","  dimensions:"]
                for key,axis in (("room_length","x"),("room_width","y")):
                    value=dimensions.get(key)
                    lines.extend([f"    {key}:",f"      value_m: {json.dumps(value)}",f"      axis: {axis}"])
                anchor.write_text("\n".join(lines)+"\n")
                route_doc={"status":"estimated_from_wall_pairs","estimated_m_per_unit":0.5,
                    "ci95":[0.48,0.52],"confidence":"medium",
                    "room_length_input_m":dimensions.get("room_length"),
                    "room_width_input_m":dimensions.get("room_width")}
                route.write_text(json.dumps(route_doc)+"\n")
                args=Namespace(predictions=pred,out=out,room_anchor_config=anchor,room_scale_route=route,
                    v21_root=None,room_wall_config=None,room_length_config=None,v22_source=None,
                    qwen_scale_evidence=None,furniture_priors=None,bootstrap=30,seed=3,
                    min_objects=3,min_categories=2,conflict_floor_relative=0.20)
                result=run_metric_scale(args)
                metric=json.loads((out/"predictions_metric.json").read_text())
                self.assertEqual(result["route_family"],"room_anchor")
                self.assertAlmostEqual(metric["objects"][0]["estimated_dimensions_m"]["H"],0.75,places=7)

    def test_qwen_floorplan_values_are_written_to_a_private_route_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);pred=root/"predictions.json";template=root/"template.yaml";qwen=root/"qwen.json";out=root/"out"
            wall=root/"wall.yaml";length_method=root/"length.yaml";wall.write_text("{}\n");length_method.write_text("{}\n")
            pred.write_text(json.dumps({"objects":[_object()]})+"\n")
            template.write_text("room_anchors:\n  enabled: true\n  dimensions:\n    room_length:\n      value_m: null\n      axis: x\n    room_width:\n      value_m: null\n      axis: y\n")
            qwen.write_text(json.dumps({"scale_source":"room_anchor","room_anchor_candidates":[
                {"anchor_id":"A","room_axis":"long_axis","dimension_value_m":4.8,"confidence":0.98}]})+"\n")
            observed={}
            def fake_room_solver(route_args):
                observed["route"]=route_args.route
                import yaml
                observed["config"]=yaml.safe_load(route_args.anchor_config.read_text())
                route_dir=route_args.project_root/"runs"/route_args.run_id;route_dir.mkdir(parents=True)
                (route_dir/"scale_route.json").write_text(json.dumps({"status":"synthetic_room_route",
                    "estimated_m_per_unit":0.6,"ci95":[0.58,0.62],"confidence":"medium",
                    "room_length_input_m":4.8})+"\n")
                return {}
            args=Namespace(predictions=pred,out=out,room_anchor_config=template,room_scale_route=None,
                v21_root=root,room_wall_config=wall,room_length_config=length_method,v22_source=root,
                qwen_scale_evidence=qwen,furniture_priors=None,bootstrap=20,seed=2,
                min_objects=3,min_categories=2,conflict_floor_relative=0.20)
            with patch.object(metric_scale_module,"run_room_anchor_route",side_effect=fake_room_solver):
                result=run_metric_scale(args)
            self.assertEqual(observed["route"],"room_length")
            self.assertAlmostEqual(observed["config"]["room_anchors"]["dimensions"]["room_length"]["value_m"],4.8)
            self.assertEqual(result["route_family"],"room_anchor")


if __name__=="__main__":
    unittest.main(verbosity=2)
