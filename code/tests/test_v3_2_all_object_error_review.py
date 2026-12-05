import csv
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "v3_2"))
for _module_name in ("all_object_error_review", "development_scale_ablation", "development_geometry_scale_fit", "floorplan_metric_scale", "mapanything_metric_scale", "metric_scale_workflow", "qwen_prior_metric_scale", "metric_dimensions"):
    sys.modules.pop(_module_name, None)
from all_object_error_review import review_all_objects


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


class V32AllObjectReviewTests(unittest.TestCase):
    def test_reports_every_prediction_and_applies_reviewed_postfreeze_map(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            prediction_root = root / "predictions"
            gt_root = root / "ground_truth"
            out = root / "review"
            prediction_root.mkdir(); gt_root.mkdir()

            prediction = {
                "ground_truth_used": False,
                "scale_m_per_vggt_unit": 2.9,
                "objects": [
                    {"physical_object_id": "obj1", "name": "desk", "category": "desk",
                     "estimated_dimensions_m": {"L": .4, "W": .3, "H": .75}},
                    {"physical_object_id": "obj2", "name": "cabinet", "category": "cabinet",
                     "estimated_dimensions_m": {"L": .8, "W": .4, "H": 2.0}},
                    {"physical_object_id": "obj3", "name": "window", "category": "window",
                     "estimated_dimensions_m": {"L": 1.2, "H": 1.0}},
                    {"physical_object_id": "obj4", "name": "low cabinet", "category": "cabinet",
                     "estimated_dimensions_m": {"L": .85, "W": .4}},
                ],
            }
            prediction_path = prediction_root / "predictions_metric.json"
            prediction_path.write_text(json.dumps(prediction), encoding="utf-8")
            digest = hashlib.sha256(prediction_path.read_bytes()).hexdigest()
            freeze = {"freeze_schema": "test-v1", "prediction_files": [
                {"relative_path": prediction_path.name, "bytes": prediction_path.stat().st_size,
                 "sha256": digest}]}
            freeze_path = prediction_root / "FINAL_PREDICTIONS_FROZEN.json"
            freeze_path.write_text(json.dumps(freeze), encoding="utf-8")
            freeze_sha = hashlib.sha256(freeze_path.read_bytes()).hexdigest()
            (prediction_root / "FINAL_PREDICTIONS_FROZEN.sha256").write_text(
                f"{freeze_sha}  {freeze_path.name}\n", encoding="ascii")

            write_csv(gt_root / "ground_truth_object_map.csv",
                ["ground_truth_physical_object_id", "predicted_physical_object_id", "match_status",
                 "ambiguity", "reviewed_after_prediction_freeze"], [
                    {"ground_truth_physical_object_id": "gt_desk", "predicted_physical_object_id": "obj1",
                     "match_status": "confirmed", "ambiguity": "false", "reviewed_after_prediction_freeze": "true"},
                    {"ground_truth_physical_object_id": "gt_cabinet", "predicted_physical_object_id": "",
                     "match_status": "ambiguous", "ambiguity": "true", "reviewed_after_prediction_freeze": "true"},
                    {"ground_truth_physical_object_id": "gt_low_cabinet", "predicted_physical_object_id": "",
                     "match_status": "ambiguous", "ambiguity": "true", "reviewed_after_prediction_freeze": "true"},
                ])
            write_csv(gt_root / "ground_truth_measurements.csv",
                ["physical_object_id", "object_name", "measurement_axis", "actual_value", "unit",
                 "complete_measurement", "ambiguity", "match_status", "original_file"], [
                    {"physical_object_id": "gt_desk", "object_name": "desk", "measurement_axis": "L",
                     "actual_value": ".5", "unit": "m", "complete_measurement": "true", "ambiguity": "false",
                     "match_status": "ambiguous", "original_file": "a.jpg"},
                    {"physical_object_id": "gt_desk", "object_name": "desk", "measurement_axis": "W",
                     "actual_value": ".25", "unit": "m", "complete_measurement": "true", "ambiguity": "false",
                     "match_status": "ambiguous", "original_file": "b.jpg"},
                    {"physical_object_id": "gt_desk", "object_name": "desk", "measurement_axis": "H",
                     "actual_value": ".75", "unit": "m", "complete_measurement": "true", "ambiguity": "false",
                     "match_status": "ambiguous", "original_file": "c.jpg"},
                    {"physical_object_id": "gt_cabinet", "object_name": "cabinet", "measurement_axis": "H",
                     "actual_value": "2", "unit": "m", "complete_measurement": "true", "ambiguity": "false",
                     "match_status": "confirmed", "original_file": "d.jpg"},
                    {"physical_object_id": "gt_low_cabinet", "object_name": "white low cabinet", "measurement_axis": "L",
                     "actual_value": ".9", "unit": "m", "complete_measurement": "true", "ambiguity": "false",
                     "match_status": "confirmed", "original_file": "e.jpg"},
                ])

            identity_review = root / "postfreeze_identity_review.csv"
            write_csv(identity_review,
                ["ground_truth_physical_object_id", "predicted_physical_object_id", "match_status",
                 "ambiguity", "reviewed_after_prediction_freeze", "mapping_evidence"], [
                    {"ground_truth_physical_object_id": "gt_cabinet", "predicted_physical_object_id": "obj2",
                     "match_status": "confirmed", "ambiguity": "false", "reviewed_after_prediction_freeze": "true",
                     "mapping_evidence": "distinct reviewed object position after freeze"},
                ])
            result = review_all_objects(prediction_root, gt_root, out, identity_review)
            self.assertEqual(result["predicted_object_count"], 4)
            self.assertEqual(result["objects_with_MAPE"], 2)
            with (out / "all_object_error_review.csv").open(encoding="utf-8-sig", newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 4)
            desk = next(row for row in rows if row["physical_object_id"] == "obj1")
            self.assertAlmostEqual(float(desk["object_MAPE_percent"]), 13.3333333333, places=6)
            self.assertEqual(desk["identity_mapping_status"], "confirmed_postfreeze")
            cabinet = next(row for row in rows if row["physical_object_id"] == "obj2")
            self.assertEqual(float(cabinet["object_MAPE_percent"]), 0.0)
            self.assertEqual(cabinet["identity_mapping_status"], "confirmed_postfreeze")
            no_truth = next(row for row in rows if row["physical_object_id"] == "obj3")
            self.assertEqual(no_truth["object_MAPE_percent"], "")
            self.assertEqual(no_truth["review_status"], "ground_truth_measurement_not_recorded")
            ambiguous = next(row for row in rows if row["physical_object_id"] == "obj4")
            self.assertEqual(ambiguous["object_MAPE_percent"], "")
            self.assertEqual(ambiguous["review_status"], "identity_mapping_ambiguous")
            self.assertIn("gt_low_cabinet", ambiguous["ground_truth_candidate_ids"])
            self.assertTrue((out / "postfreeze_identity_review.csv").is_file())
            self.assertTrue((out / "V3_2_ALL_OBJECT_REVIEW_FROZEN.sha256").is_file())

    def test_review_scores_reprojection_refined_extent_not_stale_relative_field(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            prediction_root = root / "predictions"
            gt_root = root / "ground_truth"
            out = root / "review"
            prediction_root.mkdir(); gt_root.mkdir()
            prediction = {"ground_truth_used": False, "scale_m_per_vggt_unit": 2.0,
                "objects": [{"physical_object_id": "obj", "name": "cabinet", "category": "cabinet",
                    "relative_dimensions": {"L": .2, "W": .1, "H": .3},
                    "estimated_dimensions_m": {"L": .4, "W": .2, "H": .6},
                    "dimensions": {"L": {"observed_extent_relative": .3, "reprojection_refined": True},
                        "W": {"observed_extent_relative": .1, "reprojection_refined": True},
                        "H": {"observed_extent_relative": .3, "reprojection_refined": True}}}]}
            prediction_path = prediction_root / "predictions_metric.json"
            prediction_path.write_text(json.dumps(prediction), encoding="utf-8")
            freeze = {"freeze_schema": "test-v1", "prediction_files": [
                {"relative_path": prediction_path.name, "bytes": prediction_path.stat().st_size,
                 "sha256": hashlib.sha256(prediction_path.read_bytes()).hexdigest()}]}
            freeze_path = prediction_root / "FINAL_PREDICTIONS_FROZEN.json"
            freeze_path.write_text(json.dumps(freeze), encoding="utf-8")
            freeze_sha = hashlib.sha256(freeze_path.read_bytes()).hexdigest()
            (prediction_root / "FINAL_PREDICTIONS_FROZEN.sha256").write_text(
                f"{freeze_sha}  {freeze_path.name}\n", encoding="ascii")
            write_csv(gt_root / "ground_truth_object_map.csv",
                ["ground_truth_physical_object_id", "predicted_physical_object_id", "match_status", "ambiguity"], [
                    {"ground_truth_physical_object_id": "gt_obj", "predicted_physical_object_id": "obj",
                     "match_status": "confirmed", "ambiguity": "false"}])
            write_csv(gt_root / "ground_truth_measurements.csv",
                ["physical_object_id", "object_name", "measurement_axis", "actual_value", "unit",
                 "complete_measurement", "ambiguity", "match_status"], [
                    {"physical_object_id": "gt_obj", "object_name": "cabinet", "measurement_axis": "L",
                     "actual_value": ".6", "unit": "m", "complete_measurement": "true",
                     "ambiguity": "false", "match_status": "confirmed"}])
            result = review_all_objects(prediction_root, gt_root, out)
            self.assertAlmostEqual(result["object_macro_MAPE_percent"], 0.0)
            self.assertFalse(result["independent_test_result"])
            with (out / "all_object_error_review.csv").open(encoding="utf-8-sig", newline="") as stream:
                row = next(csv.DictReader(stream))
            self.assertAlmostEqual(float(row["relative_L_vggt_units"]), .3)
            self.assertAlmostEqual(float(row["predicted_L_m"]), .6)
            self.assertIn("reprojection_refined", row["relative_dimension_source_by_axis"])

    def test_prediction_freeze_is_required_before_reading_ground_truth(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            prediction_root = root / "predictions"; prediction_root.mkdir()
            gt_root = root / "ground_truth"; gt_root.mkdir()
            write_csv(gt_root / "ground_truth_object_map.csv", ["ground_truth_physical_object_id"], [])
            write_csv(gt_root / "ground_truth_measurements.csv", ["physical_object_id"], [])
            with self.assertRaisesRegex(RuntimeError, "requires a frozen V3 metric"):
                review_all_objects(prediction_root, gt_root, root / "review")


if __name__ == "__main__":
    unittest.main()
