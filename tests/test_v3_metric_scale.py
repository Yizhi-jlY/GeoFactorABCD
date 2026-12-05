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

from model_workers.scene_relation_qwen_worker import _ask_base_json, _review_metric_scale, _review_views
from metric_scale.v21_cuboid_meter import scale_all_edges
from metric_scale.v21_cuboid_meter import solve_room_width_only
from metric_scale.v22_length_anchor import solve_room_length
from metric_scale.v22_room_anchor import solve as solve_room_both
from v3_rl.floorplan_evidence import normalize_room_anchor_candidates
from v3_rl.build_scale_evidence_request import build_request
from v3_rl.metric_fusion import fuse_scale_evidence
from v3_rl.qwen_size_prior import validate_and_convert_qwen_priors
from v3_rl.run_metric_scale import run as run_metric_scale
from v3_rl.split_public_train_by_scene import split_public_train
from v3_rl.enrich_scale_evidence_visibility import enrich as enrich_scale_visibility
from v3_rl.reconcile_base_scale_selection import reconcile as reconcile_scale_selection
from evaluate_v3_reprojection_consistency import _edge_pixel_metrics
from v3_rl.train_v3_relation_grpo import _effective_prompt_text
import v3_rl.run_metric_scale as metric_scale_module
from prepare_v3_evaluator_input import prepare_v3_evaluator_input
from build_v3_office235_delivery import build_delivery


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
    def test_qwen_base_knowledge_calls_temporarily_disable_relation_adapter(self):
        from contextlib import contextmanager
        class Wrapped:
            disabled=False
            @contextmanager
            def disable_adapter(self):
                self.disabled=True
                try:yield
                finally:self.disabled=False
        class FakeQwen:
            def __init__(self):self.model=Wrapped()
            def ask_json(self,prompt,images=None):return {"base_active":self.model.disabled}
        model=FakeQwen();result=_ask_base_json(model,"size prior prompt")
        self.assertTrue(result["base_active"])
        self.assertFalse(model.model.disabled)

    def test_grpo_selection_prompt_prefers_one_clear_full_object_before_abstaining(self):
        prompt=_effective_prompt_text({"task_type":"furniture_prior_scale_selection","prompt":"select evidence"})
        self.assertIn("full-visible",prompt)
        self.assertIn("One full object",prompt)
        self.assertIn("relative_only",prompt)
        self.assertEqual(_effective_prompt_text({"task_type":"scene_relation","prompt":"relations"}),"relations")

    def test_visibility_enrichment_joins_frozen_qwen_per_view_evidence(self):
        import hashlib
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            scale_path=root/"qwen_scale_evidence.json"
            relation_path=root/"qwen_scene_relations.json"
            request_path=root/"scale_request.json"
            scale_path.write_text(json.dumps({"supporting_object_ids":["desk","window"],
                "qwen_furniture_size_priors":{},"ground_truth_used":False}))
            relation_path.write_text(json.dumps({"ground_truth_used":False,"per_view":[
                {"object_visibility":[{"physical_object_id":"desk","state":"partial"},
                    {"physical_object_id":"window","state":"full"}]},
                {"object_visibility":[{"physical_object_id":"desk","state":"full"}]}]}))
            request_path.write_text(json.dumps({"objects":[{"physical_object_id":"desk","visibility_state":"unknown"},
                {"physical_object_id":"window","visibility_state":"partial"}]}))
            for path in (scale_path,relation_path):
                freeze_path=path.with_suffix(path.suffix+".freeze.json")
                freeze_path.write_text(json.dumps({"files":[{"path":path.name,"bytes":path.stat().st_size,
                    "sha256":hashlib.sha256(path.read_bytes()).hexdigest()}]}))
                digest=hashlib.sha256(freeze_path.read_bytes()).hexdigest()
                path.with_suffix(path.suffix+".freeze.sha256").write_text(digest+"  "+freeze_path.name+"\n")
            out=root/"qwen_scale_evidence_metric_input.json"
            result=enrich_scale_visibility(scale_path,relation_path,request_path,out)
            derived=json.loads(out.read_text())
        self.assertEqual(derived["object_visibility_by_id"],{"desk":"full","window":"full"})
        self.assertEqual(result["status"],"QWEN_VISIBILITY_JOINED_AND_FROZEN")
        self.assertFalse(derived["ground_truth_used"])

    def test_rl_split_keeps_public_scenes_disjoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/"source";source.mkdir();images=source/"images";images.mkdir()
            Image.new("RGB",(8,8),"white").save(images/"scene_a.png")
            Image.new("RGB",(8,8),"black").save(images/"scene_b.png")
            manifest={"source_dataset":"arkit10_qwen","source_split":"train_only",
                "scene_sha256":[{"scene_id":"a","sha256":"a"},{"scene_id":"b","sha256":"b"}],
                "val_test_scenes_loaded":False,"office235_photos_loaded":False,"sealed_evaluator_loaded":False}
            (source/"TRAIN_DATA_MANIFEST.json").write_text(json.dumps(manifest))
            rows=[{"scene_id":"a","split":"train","task_type":"scene_relation","images":["scene_a.png"]},
                {"scene_id":"b","split":"train","task_type":"scene_relation","images":["scene_b.png"]}]
            (source/"train.jsonl").write_text("".join(json.dumps(x)+"\n" for x in rows))
            result=split_public_train(source,root/"split",["b"])
            train_ids={json.loads(x)["scene_id"] for x in (root/"split"/"train.jsonl").read_text().splitlines()}
            val_ids={json.loads(x)["scene_id"] for x in (root/"split"/"validation.jsonl").read_text().splitlines()}
        self.assertEqual(train_ids,{"a"})
        self.assertEqual(val_ids,{"b"})
        self.assertFalse(train_ids&val_ids)
        self.assertTrue(result["validation_data_is_public_training_split"])

    def test_view_review_separates_classification_and_normalizes_visibility_mapping(self):
        class FakeQwen:
            def ask_json(self,prompt,images=None):
                if "object_classifications" in prompt:
                    return {"object_classifications":[{"physical_object_id":"desk1","category":"desk",
                        "subtype":"office desk","confidence":.92}],
                        "object_visibility":{"desk1":"visible"}}
                return {"relations":[{"subject_object_id":"desk1","relation":"supported_by",
                    "object_id":"room_floor","confidence":.9,"rationale":"legs meet floor"}],
                    "object_visibility":{"desk1":"visible"},"missed_instance_candidates":[]}
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);Image.new("RGB",(64,64),"white").save(root/"view.png")
            rows={"view_01":[{"physical_object_id":"desk1","observation_id":"view_01|inst:0",
                "category":"table","bbox_px":[4,4,60,60],"visible":"full"}]}
            images={"view_01":{"normalized_path":"view.png","source_video":None,"source_kind":"still"}}
            views,failures=_review_views(FakeQwen(),["view_01"],rows,images,root)
        self.assertEqual(failures,[])
        self.assertEqual(views[0]["object_classifications"][0]["subtype"],"office desk")
        self.assertEqual(views[0]["object_visibility"][0]["state"],"full")
        self.assertEqual(views[0]["relations"][0]["relation"],"supported_by")

    def test_builder_joins_unique_vggt_objects_with_public_priors_and_room_inputs(self):
        plan=Path("/tmp/synthetic_plan.png")
        prediction={"objects":[_object(),_object(oid="desk"),_object(oid="desk2",visibility="partial")]}
        # Two repeated records with the same physical ID collapse to one evidence row.
        prediction["objects"][1]["physical_object_id"]="desk"
        priors={"split":"train","priors":{"desk":_priors()["priors"]["desk"]}}
        config={"room_anchors":{"dimensions":{"room_length":{"value_m":4.8,"measurement_uncertainty_m":0.02},
            "room_width":{"value_m":3.0,"measurement_uncertainty_m":0.02}}}}
        request=build_request(prediction,priors,config,plan)
        self.assertEqual(len(request["objects"]),2)
        self.assertEqual({x["room_axis"] for x in request["room_anchor_candidates"]},{"long_axis","short_axis"})
        self.assertIn("desk",request["public_prior_categories"])
        self.assertEqual(request["floorplan_image_path"],str(plan.resolve()))
        self.assertFalse(request["data_provenance"]["office_furniture_measurements_loaded"])

    def test_explicit_units_and_axes_are_normalized(self):
        rows=[{"anchor_id":"A","value":480,"unit":"cm","room_axis":"long_axis","confidence":0.96},
              {"anchor_id":"B","dimension_value_m":3.0,"room_axis":"short_axis","confidence":0.98}]
        result=normalize_room_anchor_candidates(rows,None,0.75)
        self.assertEqual(len(result),2)
        self.assertAlmostEqual(result[0]["dimension_value_m"],4.8,places=6)
        self.assertAlmostEqual(result[1]["dimension_value_m"],3.0,places=6)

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
                    return {"room_anchor_candidates":[{"anchor_id":"plan_long","label_text":"480 cm",
                        "value":480,"unit":"cm","room_axis":"long_axis","confidence":0.97,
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
        self.assertAlmostEqual(result["room_anchor_candidates"][0]["dimension_value_m"],4.8,places=6)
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

    def test_qwen_size_prior_requests_are_per_subtype_and_preserve_all_results(self):
        class FakeQwen:
            max_new_tokens=900
            def __init__(self):self.prior_contexts=[]
            def ask_json(self,prompt,images=None):
                if "single furniture subtype" in prompt:
                    context=json.loads(prompt.rsplit("\n",1)[-1])
                    self.prior_contexts.append(context)
                    key=context["prior_key"];category=context["category"];subtype=context["visually_supported_subtype"]
                    return {"furniture_size_priors":[{"prior_key":key,"category":category,"subtype":subtype,
                        "confidence":.8,"typical_range_m":{"L":[1.0,1.4],"W":[.5,.7],"H":[.68,.78]},
                        "plausible_range_m":{"L":[.8,1.8],"W":[.35,.9],"H":[.55,.9]}}]}
                return {"scale_source":"furniture_prior","supporting_object_ids":["desk","chair","window"],
                    "category_by_object":{"desk":"office_desk","chair":"office_chair","window":"window"},
                    "rationale":"two unique objects with explicit Qwen priors"}
        request={"room_geometry_axes":{"long_axis":"x","short_axis":"y"},
            "objects":[_object("desk","desk"),_object("chair","chair"),_object("window","window")]}
        qwen=FakeQwen()
        result=_review_metric_scale(qwen,request,classification_by_object={
            "desk":{"category":"desk","subtype":"office desk","confidence":.9},
            "chair":{"category":"chair","subtype":"office chair","confidence":.9},
            "window":{"category":"window","subtype":"window","confidence":.9}})
        self.assertEqual(len(qwen.prior_contexts),2)
        self.assertEqual({x["prior_key"] for x in qwen.prior_contexts},{"office_desk","office_chair"})
        self.assertEqual(set(result["qwen_furniture_size_priors"]),{"office_desk","office_chair"})
        self.assertEqual(result["supporting_object_ids"],["desk","chair"])
        self.assertEqual(result["object_visibility_by_id"],{"desk":"full","chair":"full","window":"full"})
        self.assertEqual(qwen.max_new_tokens,900)
        self.assertEqual(result["qwen_prior_generation_failures"],[])


class MetricFusionTests(unittest.TestCase):
    def test_consistent_room_and_furniture_routes_share_one_scale(self):
        room={"scale_m_per_vggt_unit":0.5,"scale_ci95":[0.48,0.52],"confidence":"high","status":"complete"}
        prior={"scale_m_per_vggt_unit":0.51,"scale_ci95":[0.49,0.53],"confidence":"medium","status":"prior_supported"}
        result=fuse_scale_evidence(room,prior)
        self.assertEqual(result["status"],"approximate_estimate_fused")
        self.assertEqual(result["confidence"],"medium")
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
        self.assertEqual(result["confidence"],"low")
        self.assertLess(result["fusion_weights"]["room_anchor"],result["fusion_weights"]["public_furniture_prior"])

    def test_agreeing_low_confidence_routes_remain_low_confidence(self):
        room={"scale_m_per_vggt_unit":2.90,"scale_ci95":[2.54,3.72],
            "confidence":"low","status":"partial_extent","surface_completeness":"partial_extent"}
        furniture={"scale_m_per_vggt_unit":2.89,"scale_ci95":[2.52,3.26],
            "confidence":"low","status":"qwen_knowledge_prior_estimate"}
        result=fuse_scale_evidence(room,furniture)
        self.assertEqual(result["status"],"approximate_estimate_fused")
        self.assertEqual(result["confidence"],"low")

    def test_no_scale_evidence_returns_relative_only(self):
        result=fuse_scale_evidence(None,None)
        self.assertEqual(result["status"],"relative_only_not_identifiable")
        self.assertIsNone(result["scale_m_per_vggt_unit"])


class MetricScaleIntegrationTests(unittest.TestCase):
    def test_projection_pixel_sampler_clips_rounded_image_boundary(self):
        import numpy as np
        distance=np.zeros((10,10),dtype=np.float32)
        metrics=_edge_pixel_metrics([[9.8,5.0],[5.0,5.0],[-.2,4.0]],distance,None,10,10)
        self.assertEqual(metrics["sample_count"],1)
        self.assertEqual(metrics["nearest_evidence_hit_rate"],1.0)

    def test_public_holdout_non_gain_reconciles_to_base_qwen_furniture_supports(self):
        import hashlib
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);base=root/"base_qwen.json";current=root/"adapter_qwen.json";pred=root/"predictions.json"
            desk_prior={"category":"desk","qwen_confidence":.8,"L_log_mu":0,"W_log_mu":0,"H_log_mu":0}
            window_prior={"category":"window","qwen_confidence":.8}
            base.write_text(json.dumps({"ground_truth_used":False,"supporting_object_ids":["desk","window"],
                "object_subtype_by_id":{"desk":"desk","window":"window"},
                "qwen_furniture_size_priors":{"desk":desk_prior,"window":window_prior}}))
            current.write_text(json.dumps({"ground_truth_used":False,"room_anchor_candidates":[{"anchor_id":"length"}],
                "object_visibility_by_id":{"desk":"full","window":"full"},
                "supporting_object_ids":["desk"],"qwen_furniture_size_priors":{"desk":desk_prior}}))
            pred.write_text(json.dumps({"ground_truth_used":False,"objects":[_object("desk","desk"),
                _object("window","window")]}))
            for path in (base,current):
                freeze=path.with_suffix(path.suffix+".freeze.json")
                freeze.write_text(json.dumps({"files":[{"path":path.name,"bytes":path.stat().st_size,
                    "sha256":hashlib.sha256(path.read_bytes()).hexdigest()}]}))
                side=hashlib.sha256(freeze.read_bytes()).hexdigest()
                path.with_suffix(path.suffix+".freeze.sha256").write_text(side+"  "+freeze.name+"\n")
            out=root/"base_selection.json"
            result=reconcile_scale_selection(base,current,pred,out)
            derived=json.loads(out.read_text())
        self.assertEqual(result["supporting_object_ids"],["desk"])
        self.assertEqual(derived["scale_source"],"room_anchor_and_furniture_prior")
        self.assertIn("window",derived["support_selection_reconciliation"]["dropped_object_reasons"])

    def test_metric_viewer_shows_estimated_dimension_labels_by_default(self):
        html='<input id="show3dDimensions" type="checkbox">'
        result=metric_scale_module._enable_metric_dimension_labels(html)
        self.assertIn('id="show3dDimensions" type="checkbox" checked',result)

    def test_office235_delivery_bundles_viewer_inputs_predictions_and_matched_errors(self):
        import csv,hashlib
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);metric=root/"metric";evin=root/"eval_in";evout=root/"eval_out"
            project=root/"project";blind=project/"blind_input"/"normalized_images";blind.mkdir(parents=True)
            run=root/"run";run.mkdir();metric.mkdir();evin.mkdir();evout.mkdir()
            image=blind/"view.jpg";Image.new("RGB",(8,8),"white").save(image)
            image_sha=hashlib.sha256(image.read_bytes()).hexdigest()
            with (project/"inference_image_list.csv").open("w",newline="",encoding="utf-8") as stream:
                writer=csv.DictWriter(stream,fieldnames=["observation_id","source_kind","original_path",
                    "normalized_path","normalized_sha256"]);writer.writeheader()
                writer.writerow({"observation_id":"view1","source_kind":"still",
                    "original_path":"static/view.jpg","normalized_path":"normalized_images/view.jpg",
                    "normalized_sha256":image_sha})
            prediction={"scale_source":"room_anchor+furniture_prior","scale_confidence":"low","objects":[{
                "physical_object_id":"desk1","category":"desk","estimated_dimensions_m":{"L":1.2,"W":.6,"H":.75}}]}
            (metric/"predictions_metric.json").write_text(json.dumps(prediction))
            (metric/"v3_metric_scale_summary.json").write_text(json.dumps({
                "route_family":"room_anchor+furniture_prior","scale_m_per_vggt_unit":2.89,
                "scale_ci95":[2.5,3.2],"scale_confidence":"low",
                "room_dimensions_m":{"room_length":4.8,"room_width":3.0},
                "qwen_selected_object_ids":["desk1"]}))
            for name,content in (("object_metric_dimensions.json","{}"),("object_axis_segments_metric.json","{}"),
                ("scale_route.json","{}"),("scale_fusion_diagnostics.json","{}"),
                ("V3_METRIC_PREDICTIONS_FROZEN.json","{}"),("V3_METRIC_PREDICTIONS_FROZEN.sha256",""),
                ("viewer_v3_metric.html","<html>3d</html>"),("viewer_v3_metric_manifest.json","{}")):
                (metric/name).write_text(content)
            with (evin/"furniture_dimensions.csv").open("w",newline="",encoding="utf-8-sig") as stream:
                writer=csv.DictWriter(stream,fieldnames=["physical_object_id","L","W","H"]);writer.writeheader()
                writer.writerow({"physical_object_id":"desk1","L":1.2,"W":.6,"H":.75})
            (evin/"candidate_v3_evaluation_provenance.json").write_text("{}")
            frozen_files=[]
            for name in ("furniture_dimensions.csv","candidate_v3_evaluation_provenance.json"):
                path=evin/name;frozen_files.append({"relative_path":name,"bytes":path.stat().st_size,
                    "sha256":hashlib.sha256(path.read_bytes()).hexdigest()})
            freeze=evin/"FINAL_PREDICTIONS_FROZEN.json"
            freeze.write_text(json.dumps({"prediction_files":frozen_files}))
            freeze_sha=hashlib.sha256(freeze.read_bytes()).hexdigest()
            (evin/"FINAL_PREDICTIONS_FROZEN.sha256").write_text(freeze_sha+"  FINAL_PREDICTIONS_FROZEN.json\n")
            report={"prediction_freeze_sha256":freeze_sha,"ground_truth_used_for_inference":False,
                "furniture_dimensions":{"metrics_all_axes":{"n":1,"MAE":.02,"MAPE_percent":2.0,"RMSE":.02},
                    "metrics_by_ground_truth_axis":{"L":{"n":1,"MAE":.02,"MAPE_percent":2.0,"RMSE":.02},
                        "W":{"n":0},"H":{"n":0}}}}
            (evout/"evaluation_report.json").write_text(json.dumps(report))
            with (evout/"furniture_dimensions_evaluated.csv").open("w",newline="",encoding="utf-8-sig") as stream:
                writer=csv.DictWriter(stream,fieldnames=["physical_object_id","prediction_physical_object_id",
                    "measurement_axis","prediction_axis","prediction_m","ground_truth_m",
                    "absolute_error_cm","relative_error_percent"]);writer.writeheader()
                writer.writerow({"physical_object_id":"gt_desk","prediction_physical_object_id":"desk1",
                    "measurement_axis":"L","prediction_axis":"L","prediction_m":1.2,"ground_truth_m":1.18,
                    "absolute_error_cm":2.0,"relative_error_percent":1.69})
            projection=root/"projection";projection.mkdir()
            projection_rows=[{"physical_object_id":"desk1","axis":"L","status":"visible_matched",
                "median_nearest_evidence_distance_px":4.0},
                {"physical_object_id":"desk1","axis":"L","status":"projection_mismatch",
                "median_nearest_evidence_distance_px":20.0}]
            with (projection/"projection_by_edge.csv").open("w",newline="",encoding="utf-8-sig") as stream:
                writer=csv.DictWriter(stream,fieldnames=list(projection_rows[0]));writer.writeheader();writer.writerows(projection_rows)
            (projection/"projection_consistency_summary.json").write_text(json.dumps({
                "projected_edge_observation_count":2,"overlay_image_count":1}))
            overlay_dir=projection/"projection_overlays";overlay_dir.mkdir()
            Image.new("RGB",(8,8),"white").save(overlay_dir/"still_still_IMG_20261201_155603_projected.jpg")
            metric_freeze_sha=hashlib.sha256((metric/"V3_METRIC_PREDICTIONS_FROZEN.json").read_bytes()).hexdigest()
            projection_files=[projection/"projection_by_edge.csv",projection/"projection_consistency_summary.json",
                overlay_dir/"still_still_IMG_20261201_155603_projected.jpg"]
            projection_freeze={"prediction_freeze_sha256":metric_freeze_sha,"ground_truth_used":False,
                "files":[{"path":path.relative_to(projection).as_posix(),"bytes":path.stat().st_size,
                    "sha256":hashlib.sha256(path.read_bytes()).hexdigest()} for path in projection_files]}
            projection_freeze_path=projection/"PROJECTION_DIAGNOSTICS_FROZEN.json"
            projection_freeze_path.write_text(json.dumps(projection_freeze))
            projection_freeze_sha=hashlib.sha256(projection_freeze_path.read_bytes()).hexdigest()
            (projection/"PROJECTION_DIAGNOSTICS_FROZEN.sha256").write_text(
                projection_freeze_sha+"  PROJECTION_DIAGNOSTICS_FROZEN.json\n")
            out=root/"delivery"
            result=build_delivery(metric,evin,evout,project,out,run,projection_root=projection)
            report_text=(out/"README_Office235_V3.md").read_text()
            viewer_exists=(out/"viewer_v3_metric.html").is_file()
            projection_overlay_exists=(out/"projection_diagnostics"/"projection_overlays"/
                "still_still_IMG_20261201_155603_projected.jpg").is_file()
            with (out/"furniture_predictions_and_errors.csv").open(encoding="utf-8-sig",newline="") as stream:
                combined=list(csv.DictReader(stream))
        self.assertEqual(result["input_image_count"],1)
        self.assertTrue(viewer_exists)
        self.assertIn("4.800 m",report_text)
        self.assertIn("3.000 m",report_text)
        self.assertIn("图像边界匹配率",report_text)
        self.assertIn("50.0%",report_text)
        self.assertIn("19.2 px",report_text)
        self.assertTrue(projection_overlay_exists)
        self.assertIn("still_still_IMG_20261201_155603_projected.jpg",report_text)
        self.assertEqual(combined[0]["ground_truth_object_id_L"],"gt_desk")
        self.assertFalse((out/"ground_truth_measurements.csv").exists())

    def test_v3_evaluator_package_freezes_furniture_but_excludes_room_calibration_target(self):
        import hashlib
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);metric=root/"metric";base=root/"base";metric.mkdir();base.mkdir()
            pred={"ground_truth_used":False,"scale_source":"room_anchor+furniture_prior",
                "scale_confidence":"low","scale_status":"approximate_metric_estimate",
                "objects":[{"physical_object_id":"desk1","category":"desk","center":[0,0,0],
                    "estimated_dimensions_m":{"L":1.2,"W":.6,"H":.75},
                    "dimensions":{"L":{"confidence":.5},"W":{"confidence":.4},"H":{"confidence":.3}},
                    "observed_extent":{"L":2.0,"W":1.0,"H":1.25},"observation_ids":["v1"]}]}
            files={"predictions_metric.json":json.dumps(pred),
                "object_metric_dimensions.json":json.dumps({"objects":[]}),
                "object_axis_segments_metric.json":json.dumps({"objects":[]})}
            for name,value in files.items():(metric/name).write_text(value)
            freeze_files=[{"path":name,"bytes":(metric/name).stat().st_size,
                "sha256":hashlib.sha256((metric/name).read_bytes()).hexdigest()} for name in files]
            metric_freeze=metric/"V3_METRIC_PREDICTIONS_FROZEN.json"
            metric_freeze.write_text(json.dumps({"files":freeze_files}))
            digest=hashlib.sha256(metric_freeze.read_bytes()).hexdigest()
            (metric/"V3_METRIC_PREDICTIONS_FROZEN.sha256").write_text(digest+"  V3_METRIC_PREDICTIONS_FROZEN.json\n")
            base_freeze=base/"FINAL_PREDICTIONS_FROZEN.json";base_freeze.write_text("{}")
            base_digest=hashlib.sha256(base_freeze.read_bytes()).hexdigest()
            (base/"FINAL_PREDICTIONS_FROZEN.sha256").write_text(base_digest+"  FINAL_PREDICTIONS_FROZEN.json\n")
            (base/"instance_associations.json").write_text(json.dumps({"observation_associations":[]}))
            out=root/"evaluator_input"
            result=prepare_v3_evaluator_input(metric,base,out)
            room=json.loads((out/"room_reconstruction.json").read_text())
            frozen=json.loads((out/"FINAL_PREDICTIONS_FROZEN.json").read_text())
            with (out/"furniture_dimensions.csv").open(encoding="utf-8-sig",newline="") as stream:
                dimensions=list(__import__("csv").DictReader(stream))
        self.assertEqual(result["status"],"V3_EVALUATOR_INPUT_FROZEN")
        self.assertEqual(room["units"],"relative VGGT units")
        self.assertFalse(room["room_extent_horizontal_vertical"])
        self.assertFalse(frozen["room_metric_extent_is_independent_target"])
        self.assertAlmostEqual(float(dimensions[0]["L"]),1.2)

    def test_qwen_elicited_ranges_drive_prior_only_scale_without_room_dimensions(self):
        raw={"object_subtype_by_id":{"desk":"synthetic_desk"},"furniture_size_priors":[{
            "prior_key":"synthetic_desk","category":"desk","subtype":"office desk","confidence":.8,
            "typical_range_m":{"L":[1.1,1.5],"W":[.55,.8],"H":[.68,.78]},
            "plausible_range_m":{"L":[.8,2.0],"W":[.4,1.0],"H":[.55,.9]} },
            {"prior_key":"window","category":"window","subtype":"window","confidence":.8,
             "typical_range_m":{"L":[1.0,2.0],"W":[.05,.2],"H":[.8,1.5]},
             "plausible_range_m":{"L":[.6,3.0],"W":[.02,.4],"H":[.5,2.5]}}]}
        prior_doc=validate_and_convert_qwen_priors(raw)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);pred=root/"predictions.json";anchor=root/"anchor.yaml";qwen=root/"qwen.json";out=root/"out"
            blind_object=_object();blind_object.pop("visibility_state")
            pred.write_text(json.dumps({"objects":[blind_object]})+"\n")
            anchor.write_text("room_anchors:\n  enabled: true\n  dimensions:\n    room_length:\n      value_m: null\n      axis: x\n    room_width:\n      value_m: null\n      axis: y\n")
            qwen_data={"scale_source":"furniture_prior",
                "category_by_object":{"desk":"synthetic_desk","window":"window"},
                "supporting_object_ids":["desk","window"],
                "object_subtype_by_id":{"desk":"synthetic_desk","window":"window"},
                "object_visibility_by_id":{"desk":"partial","window":"full"},
                "qwen_furniture_size_priors":prior_doc["qwen_furniture_size_priors"],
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
        self.assertEqual(route["furniture_prior_candidate"]["selected_object_ids"],["desk"])
        self.assertGreater(route["estimated_m_per_unit"],0)
        self.assertEqual(metric["objects"][0]["metric_label_status"],"approximate_estimated_not_measured")

    def test_direct_plan_anchors_run_through_v21_wall_solver_and_shared_scale(self):
        import numpy as np
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);v21=root/"frozen_v21";v21.mkdir()
            out=root/"v3_metric";pred=root/"relative_predictions.json"
            anchor=root/"anchor_template.yaml";qwen=root/"qwen_plan_evidence.json"
            wall_cfg=root/"wall.yaml";length_cfg=root/"length.yaml"
            rng=np.random.default_rng(4);room_length_m,room_width_m,true_scale=4.8,3.0,2.8
            length,width,height=room_length_m/true_scale,room_width_m/true_scale,2.5/true_scale;walls=[]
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
                {"anchor_id":"A","dimension_value_m":room_length_m,"room_axis":"long_axis","confidence":.98},
                {"anchor_id":"B","dimension_value_m":room_width_m,"room_axis":"short_axis","confidence":.98}]}))
            args=Namespace(predictions=pred,out=out,room_anchor_config=anchor,room_scale_route=None,
                v21_root=v21,room_wall_config=wall_cfg,room_length_config=length_cfg,v22_source=REPO/"code"/"metric_scale",
                qwen_scale_evidence=qwen,furniture_priors=None,bootstrap=40,seed=5,
                min_objects=3,min_categories=2,conflict_floor_relative=.2)
            metric_object={**_object(),"dimensions":{
                "L":{"observed_extent_relative":.4,"confidence":.9},
                "W":{"observed_extent_relative":.2,"confidence":.9},
                "H":{"observed_extent_relative":.6,"confidence":.9}},
                "observed_extent":{"L":.4,"W":.2,"H":.6}}
            pred.write_text(json.dumps({"room_id":"synthetic","objects":[metric_object]}))
            result=run_metric_scale(args)
            metric=json.loads((out/"predictions_metric.json").read_text())
        self.assertEqual(result["route_family"],"room_anchor")
        self.assertAlmostEqual(result["scale_m_per_vggt_unit"],2.8,delta=.03)
        dims=metric["objects"][0]["estimated_dimensions_m"]
        self.assertAlmostEqual(dims["L"],1.12,delta=.08)
        self.assertAlmostEqual(dims["W"],.56,delta=.08)
        self.assertAlmostEqual(dims["H"],1.68,delta=.08)
        self.assertEqual(metric["room_anchor_inputs"]["room_length"]["value_m"],4.8)
        self.assertEqual(metric["room_anchor_inputs"]["room_width"]["value_m"],3.0)

    def test_existing_v21_wall_solver_routes_on_synthetic_room_geometry(self):
        import numpy as np
        rng=np.random.default_rng(4);room_length_m,room_width_m,true_scale=4.8,3.0,2.8
        length,width,height=room_length_m/true_scale,room_width_m/true_scale,2.5/true_scale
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
            "room_length":{"value_m":room_length_m,"measurement_uncertainty_m":.02},
            "room_width":{"value_m":room_width_m,"measurement_uncertainty_m":.02}}}}
        both,_=solve_room_both(points,cameras,both_anchor,wall_cfg,boot=30,seed=5,objects=objects)
        self.assertEqual(both["status"],"estimated_from_observed_wall_pairs")
        self.assertAlmostEqual(both["estimated_m_per_unit"],2.8,delta=.03)
        length_anchor={"room_anchors":{"enabled":True,"dimensions":{
            "room_length":{"value_m":room_length_m,"measurement_uncertainty_m":.02},"room_width":{"value_m":None}}}}
        length_route=solve_room_length(points,cameras,length_anchor,
            {"room_wall":wall_cfg,"length_fallback":{"use_door_window_wall_plane_center_span_as_diagnostic":True}},
            seed=5,objects=objects)
        self.assertIn(length_route["status"],{
            "estimated_from_room_length_wall_pairs","estimated_from_door_window_center_span_length_partial"})
        if length_route["status"]=="estimated_from_door_window_center_span_length_partial":
            self.assertFalse(length_route["length_is_complete_room_boundary"])
        width_anchor={"room_anchors":{"enabled":True,"dimensions":{
            "room_length":{"value_m":None},"room_width":{"value_m":room_width_m,"measurement_uncertainty_m":.02}}}}
        width_route=solve_room_width_only(points,cameras,objects,width_anchor,wall_cfg,seed=5)
        if width_route.get("estimated_m_per_unit") is not None:
            self.assertAlmostEqual(width_route["estimated_m_per_unit"],2.8,delta=.03)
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
        frozen_paths=[row["path"] for row in frozen["files"]]
        self.assertEqual(len(frozen_paths),len(set(frozen_paths)))
        self.assertIn("room_scale_route",frozen["input_sha256"])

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
