from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

CODE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(CODE))
from prepare_sealed_evaluation import prepare


class SealedEvaluationGuardTests(unittest.TestCase):
    def test_sealed_source_is_not_opened_before_prediction_freeze(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)/"predictions";root.mkdir(); archive=Path(td)/"synthetic.zip"; sealed=Path(td)/"sealed"
            # Deliberately point at a nonexistent archive: the freeze gate must fail first.
            with self.assertRaisesRegex(RuntimeError,"before FINAL_PREDICTIONS_FROZEN"):
                prepare(root,archive,sealed)
            self.assertFalse(sealed.exists())

    def test_evaluator_copy_requires_freeze_and_keeps_boundary(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)/"predictions";root.mkdir(); archive=Path(td)/"synthetic.zip"; sealed=Path(td)/"sealed"
            (root/"FINAL_PREDICTIONS_FROZEN.json").write_text(
                json.dumps({"prediction_files":[]}),encoding="utf-8")
            with ZipFile(archive,"w") as z:
                z.writestr("03.jpg",b"synthetic-test-bytes")
                z.writestr("measurements.md",b"synthetic-test-record")
                z.writestr("01.mp4",b"room-video-not-sealed")
            result=prepare(root,archive,sealed)
            self.assertEqual(result["extracted_measurement_source_count"],2)
            self.assertTrue((sealed/"raw_measurement_sources"/"03.jpg").is_file())
            self.assertFalse((sealed/"raw_measurement_sources"/"01.mp4").exists())
            self.assertFalse((root/"blind_input").exists())


if __name__=="__main__":unittest.main()
