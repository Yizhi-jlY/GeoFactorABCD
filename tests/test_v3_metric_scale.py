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
from metric_scale.v21_cuboid_meter import solve_room_width_only
from metric_scale.v22_length_anchor import solve_room_length
from metric_scale.v22_room_anchor import solve as solve_room_both
from v3_rl.floorplan_evidence import normalize_room_anchor_candidates
from v3_rl.build_scale_evidence_request import build_request
from v3_rl.metric_fusion import fuse_scale_evidence
from v3_rl.qwen_size_prior import validate_and_convert_qwen_priors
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

    def test_qwen_reads_plan_and_elicits_furniture_ranges_directly(self):
        class FakeQwen:
            def __init__(self):self.calls=[]
            def ask_json(self,prompt,images=None):
                self.calls.append((prompt,images))
                if len(self.calls)==1:
                    return {"room_anchor_candidates":[{"anchor_id":"plan_long","label_text":"477 cm",
                        "value":477,"unit":"cm","room_axis":"long_axis","confidence":0.97,
                        "dimension_line_evidence":"dimension line follows the long room walls"}],
                        "axis_mapping":{},"rationale":"explicit plan label"}
                if len(self.calls)==2:
                    return {"object_subtype_by_id":{"office_desk":"office desk"},
                        "furniture_size_priors":[{"prior_key":"office_desk","category":"desk",
                            "subtype":"office desk","confidence":0.82,
                            "typical_range_m":{"L":[1.0,1.4],"W":[.5,.7],"H":[.68,.78]},
                            "plausible_range_m":{"L":[.8,1.8],"W":[.35,.9],"H":[.55,.9]},
                            "rationale":"general knowledge range"}]}
                return {"scale_source":"furniture_prior","supporting_object_ids":["desk"],
                    "category_by_object":{"desk":"office_desk"},"rationale":"visible unique desk with a Qwen range prior"}
        with tempfile.TemporaryDirectory() as tmp:
            image_path=Path(tmp)/"plan.png";Image.new("RGB",(160,120),"white").save(image_path)
            visible_obj={**_object(),"category":"unknown_boxed_object","prior_distribution":None}
            request={"floorplan_image_path":str(image_path),"minimum_anchor_confidence":0.75,
                "room_geometry_axes":{"long_axis":"x","short_axis":"y"},
                "objects":[visible_obj]}
            qwen=FakeQwen();result=_review_metric_scale(qwen,request,
                classification_by_object={"desk":{"category":"desk","subtype":"office desk","confidence":.9}})
        self.assertEqual(len(qwen.calls),3)
        self.assertIsNotNone(qwen.calls[0][1])
        self.assertEqual(result["scale_source"],"room_anchor_and_furniture_prior")
        self.assertAlmostEqual(result["room_anchor_candidates"][0]["dimension_value_m"],4.77,places=6)
        self.assertEqual(result["supporting_object_ids"],["desk"])
        self.assertEqual(result["category_by_object"],{"desk":"office_desk"})
        self.assertIn("office_desk",result["qwen_furniture_size_priors"])
        self.assertEqual(result["qwen_furniture_size_priors"]["office_desk"]["empirical_sample_count"],None)
        self.assertNotIn("scale_m_per_vggt_unit",result)

    def test_qwen_size_ranges_are_uncertainty_bearing_knowledge_priors(self):
        response={"object_subtype_by_id":{"id1":"desk"},"furniture_size_priors":[{
            "prior_key":"desk","category":"desk","subtype":"office desk","confidence":.8,
            "typical_range_m":{"L":[1.0,1.4],"W":[.5,.7],"H":[.68,.78]},
            "plausible_range_m":{"L":[.8,1.8],"W":[.35,.9],"H":[.55,.9]} }]}
        result=validate_and_convert_qwen_priors(response)
        prior=result["qwen_furniture_size_priors"]["desk"]
        self.assertAlmostEqual(prior["L_log_mu"],(math.log(1.0)+math.log(1.4))/2)
        self.assertGreater(prior["L_log_sigma"],.08)
        self.assertIsNone(prior["empirical_sample_count"])
        self.assertEqual(result["object_subtype_by_id"],{"id1":"desk"})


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
    def test_qwen_elicited_ranges_drive_prior_only_scale_without_room_dimensions(self):
        raw={"object_subtype_by_id":{"desk":"synthetic_desk"},"furniture_size_priors":[{
            "prior_key":"synthetic_desk","category":"desk","subtype":"office desk","confidence":.8,
            "typical_range_m":{"L":[1.1,1.5],"W":[.55,.8],"H":[.68,.78]},
            "plausible_range_m":{"L":[.8,2.0],"W":[.4,1.0],"H":[.55,.9]} }]}
        prior_doc=validate_and_convert_qwen_priors(raw)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);pred=root/"predictions.json";anchor=root/"anchor.yaml";qwen=root/"qwen.json";out=root/"out"
            pred.write_text(json.dumps({"objects":[_object()]})+"\n")
            anchor.write_text("room_anchors:\n  enabled: true\n  dimensions:\n    room_length:\n      value_m: null\n      axis: x\n    room_width:\n      value_m: null\n      axis: y\n")
            qwen_data={"scale_source":"furniture_prior","supporting_object_ids":["desk"],
                "category_by_object":{"desk":"synthetic_desk"},
                "qwen_furniture_size_priors":prior_doc["qwen_furniture_size_priors"],
                "object_subtype_by_id":{},
                "ground_truth_used":False}
            qwen.write_text(json.dumps(qwen_data)+"\n")
            args=Namespace(predictions=pred,out=out,room_anchor_config=anchor,room_scale_route=None,
                v21_root=None,room_wall_config=None,room_length_config=None,v22_source=None,
                qwen_scale_evidence=qwen,furniture_priors=None,bootstrap=50,seed=4,
                min_objects=1,min_categories=1,minimum_qwen_prior_confidence=.35,conflict_floor_relative=.2)
            result=run_metric_scale(args)
            route=json.loads((out/"scale_route.json").read_text())
            metric=json.loads((out/"predictions_metric.json").read_text())
        self.assertEqual(result["route_family"],"furniture_prior")
        self.assertEqual(route["furniture_prior_candidate"]["scale_source"],"qwen_knowledge_size_ranges")
        self.assertGreater(route["estimated_m_per_unit"],0)
        self.assertEqual(metric["objects"][0]["metric_label_status"],"approximate_estimated_not_measured")

    def test_direct_plan_anchors_run_through_v21_wall_solver_and_shared_scale(self):
        import numpy as np
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);v21=root/"frozen_v21";v21.mkdir()
            out=root/"v3_metric";pred=root/"relative_predictions.json"
            anchor=root/"anchor_template.yaml";qwen=root/"qwen_plan_evidence.json"
            wall_cfg=root/"wall.yaml";length_cfg=root/"length.yaml"
            rng=np.random.default_rng(4);length,width,height=4.0,3.0,2.5;walls=[]
            for x in (0.0,length):
                walls.append(np.c_[rng.normal(x,.004,12000),rng.uniform(0,width,12000),rng.uniform(0,height,12000)])
            for y in (0.0,width):
                walls.append(np.c_[rng.uniform(0,length,12000),rng.normal(y,.004,12000),rng.uniform(0,height,12000)])
            floor=np.c_[rng.uniform(0,length,30000),rng.uniform(0,width,30000),rng.normal(0,.003,30000)]
            for x in (0.0,length):
                floor=np.vstack([floor,np.c_[rng.normal(x,.015,6000),rng.uniform(0,width,6000),rng.normal(0,.003,6000)]])
            for y in (0.0,width):
                floor=np.vstack([floor,np.c_[rng.uniform(0,length,6000),rng.normal(y,.015,6000),rng.normal(0,.003,6000)]])
            points=np.vstack(walls+[floor])
            cameras=np.c_[rng.uniform(.1,length-.1,30),rng.uniform(.1,width-.1,30),rng.uniform(.8,1.8,30)]
            np.savez_compressed(v21/"room_cloud_aux.npz",xyz=points)
            (v21/"camera_poses.json").write_text(json.dumps({"poses":[{"camera_center_room":p.tolist()} for p in cameras]}))
            dim={"L":{"observed_extent_relative":2.0,"confidence":.9},
                 "W":{"observed_extent_relative":1.0,"confidence":.9},
                 "H":{"observed_extent_relative":1.5,"confidence":.9}}
            objs=[{"physical_object_id":"door1","category":"door","center":[.7,.3,1.0],"observed_views":4,"dimensions":dim},
                {"physical_object_id":"window1","category":"window","center":[3.5,.3,1.0],"observed_views":4,"dimensions":dim},
                {**_object(),"center":[2.0,1.5,.75],"local_axes":{"L":[1,0,0],"W":[0,1,0],"H":[0,0,1]}}]
            (v21/"predictions.json").write_text(json.dumps({"room_id":"synthetic","objects":objs}))
            (v21/"instance_associations.json").write_text(json.dumps({"objects":[],"observation_associations":[]}))
            freeze={"freeze_schema":"synthetic_test_v21_freeze","ground_truth_used_for_inference":False}
            (v21/"FINAL_PREDICTIONS_FROZEN.json").write_text(json.dumps(freeze))
            import hashlib
            fs=hashlib.sha256((v21/"FINAL_PREDICTIONS_FROZEN.json").read_bytes()).hexdigest()
            (v21/"FINAL_PREDICTIONS_FROZEN.sha256").write_text(fs+"  FINAL_PREDICTIONS_FROZEN.json\n")
            anchor.write_text("room_anchors:\n  enabled: true\n  dimensions:\n    room_length:\n      value_m: null\n      axis: x\n      measurement_uncertainty_m: null\n    room_width:\n      value_m: null\n      axis: y\n      measurement_uncertainty_m: null\n")
            wall={"bootstrap":30,"seed":5,"room_wall":{"distance_threshold_relative":.018,
                "max_tilt_deg":16,"angular_pair_tolerance_deg":12,"min_support_ratio":.025,
                "min_wall_shared_span":.45,"min_floor_span":.70,"min_boundary_witness":.08,
                "anchor_log_disagreement":.18}}
            wall_cfg.write_text(json.dumps(wall));length_cfg.write_text(json.dumps({**wall,
                "length_fallback":{"use_door_window_wall_plane_center_span_as_diagnostic":True}}))
            qwen.write_text(json.dumps({"scale_source":"room_anchor","room_anchor_candidates":[
                {"anchor_id":"A","dimension_value_m":length,"room_axis":"long_axis","confidence":.98},
                {"anchor_id":"B","dimension_value_m":width,"room_axis":"short_axis","confidence":.98}]}))
            args=Namespace(predictions=pred,out=out,room_anchor_config=anchor,room_scale_route=None,
                v21_root=v21,room_wall_config=wall_cfg,room_length_config=length_cfg,v22_source=REPO/"code"/"metric_scale",
                qwen_scale_evidence=qwen,furniture_priors=None,bootstrap=40,seed=5,
                min_objects=3,min_categories=2,conflict_floor_relative=.2)
            pred.write_text(json.dumps({"room_id":"synthetic","objects":[objs[-1]]}))
            result=run_metric_scale(args)
            metric=json.loads((out/"predictions_metric.json").read_text())
        self.assertEqual(result["route_family"],"room_anchor")
        self.assertAlmostEqual(result["scale_m_per_vggt_unit"],1.0,delta=.03)
        dims=metric["objects"][0]["estimated_dimensions_m"]
        self.assertAlmostEqual(dims["L"],2.0,delta=.08)
        self.assertAlmostEqual(dims["W"],1.0,delta=.08)
        self.assertAlmostEqual(dims["H"],1.5,delta=.08)

    def test_existing_v21_wall_solver_routes_on_synthetic_room_geometry(self):
        import numpy as np
        rng=np.random.default_rng(4);length,width,height=4.0,3.0,2.5
        walls=[]
        for x in (0.0,length):
            walls.append(np.c_[rng.normal(x,.004,12000),rng.uniform(0,width,12000),rng.uniform(0,height,12000)])
        for y in (0.0,width):
            walls.append(np.c_[rng.uniform(0,length,12000),rng.normal(y,.004,12000),rng.uniform(0,height,12000)])
        floor=np.c_[rng.uniform(0,length,30000),rng.uniform(0,width,30000),rng.normal(0,.003,30000)]
        for x in (0.0,length):
            floor=np.vstack([floor,np.c_[rng.normal(x,.015,6000),rng.uniform(0,width,6000),rng.normal(0,.003,6000)]])
        for y in (0.0,width):
            floor=np.vstack([floor,np.c_[rng.uniform(0,length,6000),rng.normal(y,.015,6000),rng.normal(0,.003,6000)]])
        points=np.vstack(walls+[floor])
        cameras=np.c_[rng.uniform(.1,length-.1,30),rng.uniform(.1,width-.1,30),rng.uniform(.8,1.8,30)]
        objects=[{"physical_object_id":"door1","category":"door","center":[.7,.3,1.0],"observed_views":4},
                 {"physical_object_id":"window1","category":"window","center":[3.5,.3,1.0],"observed_views":4}]
        wall_cfg={"distance_threshold_relative":.018,"max_tilt_deg":16,"angular_pair_tolerance_deg":12,
            "min_support_ratio":.025,"min_wall_shared_span":.45,"min_floor_span":.70,
            "min_boundary_witness":.08,"anchor_log_disagreement":.18}
        both_anchor={"room_anchors":{"enabled":True,"dimensions":{
            "room_length":{"value_m":length,"measurement_uncertainty_m":.02},
            "room_width":{"value_m":width,"measurement_uncertainty_m":.02}}}}
        both,_=solve_room_both(points,cameras,both_anchor,wall_cfg,boot=30,seed=5,objects=objects)
        self.assertEqual(both["status"],"estimated_from_observed_wall_pairs")
        self.assertAlmostEqual(both["estimated_m_per_unit"],1.0,delta=.03)
        length_anchor={"room_anchors":{"enabled":True,"dimensions":{
            "room_length":{"value_m":length,"measurement_uncertainty_m":.02},"room_width":{"value_m":None}}}}
        length_route=solve_room_length(points,cameras,length_anchor,
            {"room_wall":wall_cfg,"length_fallback":{"use_door_window_wall_plane_center_span_as_diagnostic":True}},
            seed=5,objects=objects)
        self.assertIn(length_route["status"],{
            "estimated_from_room_length_wall_pairs","estimated_from_door_window_center_span_length_partial"})
        if length_route["status"]=="estimated_from_door_window_center_span_length_partial":
            self.assertFalse(length_route["length_is_complete_room_boundary"])
        width_anchor={"room_anchors":{"enabled":True,"dimensions":{
            "room_length":{"value_m":None},"room_width":{"value_m":width,"measurement_uncertainty_m":.02}}}}
        width_route=solve_room_width_only(points,cameras,objects,width_anchor,wall_cfg,seed=5)
        if width_route.get("estimated_m_per_unit") is not None:
            self.assertAlmostEqual(width_route["estimated_m_per_unit"],1.0,delta=.03)
        else:
            self.assertIn(width_route["status"],{"partial_extent_or_inconsistent_width_wall_pairs",
                "not_identifiable_missing_door_or_window_center"})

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
