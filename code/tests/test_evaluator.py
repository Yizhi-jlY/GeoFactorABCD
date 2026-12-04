from __future__ import annotations

import sys
import unittest
from pathlib import Path

CODE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(CODE))
from evaluator import _axis_eval, _association_eval


class EvaluatorTests(unittest.TestCase):
    def test_horizontal_axes_may_swap_but_height_stays_vertical(self):
        predictions={"R01_desk_01":{"physical_object_id":"R01_desk_01","L":"1.7","W":"4.3","H":"2.1",
                                     "L_confidence":"0.9","W_confidence":"0.9","H_confidence":"0.9",
                                     "scale_source":"blind model scale"}}
        gt=[{"physical_object_id":"R01_desk_01","object_name":"desk","measurement_axis":"L",
             "actual_value":"4.3","unit":"m","match_status":"confirmed","complete_measurement":"true","ambiguity":"false"},
            {"physical_object_id":"R01_desk_01","object_name":"desk","measurement_axis":"W",
             "actual_value":"1.7","unit":"m","match_status":"confirmed","complete_measurement":"true","ambiguity":"false"},
            {"physical_object_id":"R01_desk_01","object_name":"desk","measurement_axis":"H",
             "actual_value":"2.1","unit":"m","match_status":"confirmed","complete_measurement":"true","ambiguity":"false"}]
        result=_axis_eval(predictions,gt)
        self.assertEqual(result["metrics_all_axes"]["n"],3)
        mappings={x["measurement_axis"]:x["prediction_axis"] for x in result["matched_axis_rows"]}
        self.assertEqual(mappings,{"L":"W","W":"L","H":"H"})
        self.assertAlmostEqual(result["metrics_all_axes"]["MAE"],0.0)

    def test_missing_or_ambiguous_values_are_not_zero_filled(self):
        predictions={"R01_sofa_01":{"physical_object_id":"R01_sofa_01","L":None,"W":"1.2","H":None}}
        gt=[{"physical_object_id":"R01_sofa_01","object_name":"sofa","measurement_axis":"L",
             "actual_value":"3.4","unit":"m","match_status":"ambiguous","complete_measurement":"true","ambiguity":"true"},
            {"physical_object_id":"R01_sofa_01","object_name":"sofa","measurement_axis":"H",
             "actual_value":"2.2","unit":"m","match_status":"confirmed","complete_measurement":"false","ambiguity":"false"}]
        result=_axis_eval(predictions,gt)
        self.assertEqual(result["metrics_all_axes"]["n"],0)
        self.assertIsNone(result["metrics_all_axes"]["MAE"])
        self.assertTrue(result["skipped"])

    def test_postfreeze_object_map_matches_gt_without_changing_prediction_id(self):
        predictions={"R01_sample_01":{"physical_object_id":"R01_sample_01","L":None,"W":None,"H":None}}
        # Synthetic evaluator fixture only; this is not a measurement from the office case.
        gt=[{"physical_object_id":"GT_sample_1","object_name":"sample object","measurement_axis":"L",
             "actual_value":"2.731","unit":"m","match_status":"confirmed","complete_measurement":"true","ambiguity":"false"}]
        mapping={"GT_sample_1":{"ground_truth_physical_object_id":"GT_sample_1",
                              "predicted_physical_object_id":"R01_sample_01","match_status":"confirmed",
                              "ambiguity":"false","mapping_evidence":"post-freeze visual review"}}
        result=_axis_eval(predictions,gt,mapping)
        self.assertEqual(result["metrics_all_axes"]["n"],0)
        self.assertEqual(result["skipped"][0]["prediction_physical_object_id"],"R01_sample_01")
        self.assertEqual(result["skipped"][0]["reason"],"missing_prediction_or_gt_not_zero_filled")

    def test_ambiguous_postfreeze_identity_mapping_is_excluded(self):
        predictions={"R01_sample_01":{"physical_object_id":"R01_sample_01","L":"3.2","W":"1.1","H":"2.4"}}
        # Synthetic evaluator fixture only; this is not a measurement from the office case.
        gt=[{"physical_object_id":"GT_sample_1","object_name":"sample object","measurement_axis":"L",
             "actual_value":"2.731","unit":"m","match_status":"confirmed","complete_measurement":"true","ambiguity":"false"}]
        mapping={"GT_sample_1":{"predicted_physical_object_id":"R01_sample_01","match_status":"ambiguous",
                              "ambiguity":"true","mapping_evidence":"identity unresolved"}}
        result=_axis_eval(predictions,gt,mapping)
        self.assertEqual(result["metrics_all_axes"]["n"],0)
        self.assertEqual(result["skipped"][0]["reason"],"identity_mapping_ambiguous_or_unconfirmed")

    def test_non_unique_gt_to_prediction_mapping_is_excluded(self):
        predictions={"R01_sample_01":{"physical_object_id":"R01_sample_01","L":"3.2","W":"1.1","H":"2.4"}}
        # Synthetic fixture: two GT labels cannot validate one prediction twice.
        gt=[{"physical_object_id":"GT_sample_A","object_name":"sample A","measurement_axis":"L",
             "actual_value":"2.731","unit":"m","match_status":"confirmed","complete_measurement":"true","ambiguity":"false"},
            {"physical_object_id":"GT_sample_B","object_name":"sample B","measurement_axis":"L",
             "actual_value":"2.731","unit":"m","match_status":"confirmed","complete_measurement":"true","ambiguity":"false"}]
        mapping={pid:{"predicted_physical_object_id":"R01_sample_01","match_status":"confirmed",
                      "ambiguity":"false","mapping_evidence":"synthetic collision fixture"}
                 for pid in ("GT_sample_A","GT_sample_B")}
        result=_axis_eval(predictions,gt,mapping)
        self.assertEqual(result["metrics_all_axes"]["n"],0)
        self.assertEqual(len(result["skipped"]),2)
        self.assertTrue(all(x["reason"]=="non_unique_gt_to_prediction_mapping" for x in result["skipped"]))

    def test_pairwise_association_scores_splits_and_merges_without_id_mapping(self):
        predictions=[{"observation_id":"o1","physical_object_id":"p1"},
                     {"observation_id":"o2","physical_object_id":"p1"},
                     {"observation_id":"o3","physical_object_id":"p2"},
                     {"observation_id":"o4","physical_object_id":"p1"}]
        gt=[{"observation_id":"o1","physical_object_id":"GT_A","match_status":"confirmed","ambiguity":"false"},
            {"observation_id":"o2","physical_object_id":"GT_A","match_status":"confirmed","ambiguity":"false"},
            {"observation_id":"o3","physical_object_id":"GT_A","match_status":"confirmed","ambiguity":"false"},
            {"observation_id":"o4","physical_object_id":"GT_B","match_status":"confirmed","ambiguity":"false"}]
        result=_association_eval(predictions,gt)
        self.assertEqual((result["TP"],result["FP"],result["FN"],result["TN"]),(1,2,2,1))
        self.assertEqual(result["n_pairs"],6)
        self.assertEqual(result["split_gt_objects"],{"GT_A":["p1","p2"]})
        self.assertEqual(result["overmerged_prediction_objects"],{"p1":["GT_A","GT_B"]})

    def test_non_lwh_measurement_axis_is_reported_as_not_comparable(self):
        predictions={"R01_sample_printer":{"physical_object_id":"R01_sample_printer","L":"1.4","W":".8","H":".9"}}
        gt=[{"physical_object_id":"GT_sample_printer","object_name":"sample printer","measurement_axis":"top_depth",
             "actual_value":"0.271","unit":"m","match_status":"confirmed","complete_measurement":"true","ambiguity":"false"}]
        mapping={"GT_sample_printer":{"predicted_physical_object_id":"R01_sample_printer","match_status":"confirmed",
                                       "ambiguity":"false","mapping_evidence":"synthetic fixture"}}
        result=_axis_eval(predictions,gt,mapping)
        self.assertEqual(result["metrics_all_axes"]["n"],0)
        self.assertTrue(any(x["reason"]=="gt_measurement_axis_not_mapped_to_prediction_LWH" for x in result["skipped"]))


if __name__=="__main__":unittest.main()
