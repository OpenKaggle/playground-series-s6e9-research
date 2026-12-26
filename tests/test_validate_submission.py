import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from src.validate_submission import validate


HEADER = "id,Will_Buy_EV\n"
SAMPLE = HEADER + "1,0.5\n2,0.5\n"
VALID = HEADER + "1,0.1\n2,0.9\n"


class SubmissionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.sample = self.root / "sample.csv"
        self.candidate = self.root / "candidate.csv"

    def check(self, candidate, sample=SAMPLE):
        self.sample.write_bytes(sample.encode("utf-8"))
        self.candidate.write_bytes(candidate.encode("utf-8"))
        return validate(self.sample, self.candidate)

    def test_valid_receipt_and_exact_bytes(self):
        result = self.check(VALID.replace("\n", "\r\n"))
        self.assertTrue(result["all_checks_pass"])
        self.assertEqual(result["rows"], 2)
        self.assertAlmostEqual(result["prediction_mean"], 0.5)
        self.assertEqual(result["sha256"], hashlib.sha256(self.candidate.read_bytes()).hexdigest())

    def test_extra_leading_field_not_accepted_as_index(self):
        result = self.check(HEADER + "0,1,0.1\n1,2,0.9\n")
        self.assertFalse(result["checks"]["candidate_csv_schema"])
        self.assertIn("line 2", result["error"])

    def test_short_long_and_malformed_records(self):
        for text in ("1,0.2\n2\n", '1,"0.2\n', "1,0.2\n2,0.8,x\n"):
            with self.subTest(text=text):
                self.assertFalse(self.check(HEADER + text)["all_checks_pass"])

    def test_sample_schema_is_also_validated(self):
        self.assertFalse(self.check(VALID, "wrong,header\n")["checks"]["sample_csv_schema"])

    def test_ids_have_literal_identity(self):
        for sample in (SAMPLE.replace("1,", "01,"), SAMPLE.replace("1,", "1.0,")):
            self.assertFalse(self.check(VALID, sample)["checks"]["ids_match_sample_in_order"])

    def test_valid_quoted_ids_and_bom(self):
        text = '\ufeff' + HEADER + '"A,1",0.3\n"001",0.8\n'
        self.assertTrue(self.check(text, text)["all_checks_pass"])

    def test_missing_duplicate_or_reordered_ids(self):
        for rows, name in ((",0.1\n2,0.8\n", "ids_present"),
                           ("1,0.1\n1,0.8\n", "ids_unique"),
                           ("2,0.1\n1,0.8\n", "ids_match_sample_in_order")):
            with self.subTest(name=name):
                self.assertFalse(self.check(HEADER + rows)["checks"][name])

    def test_strict_json_for_invalid_predictions_and_singleton(self):
        for rows in ("1,inf\n2,0.8\n", "1,NaN\n2,0.8\n", "1,abc\n2,0.8\n", "1,0.5\n", ""):
            with self.subTest(rows=rows):
                result = self.check(HEADER + rows)
                self.assertFalse(result["all_checks_pass"])
                self.assertIsNone(result["prediction_std"])
                json.dumps(result, allow_nan=False)

    def test_range_and_nonconstant_gates_are_preserved(self):
        for rows, name in (("1,0.4\n2,1.2\n", "predictions_in_unit_interval"),
                           ("1,0.8\n2,0.8\n", "predictions_nonconstant")):
            self.assertFalse(self.check(HEADER + rows)["checks"][name])

    def test_cli_writes_same_json_on_failure(self):
        self.check(HEADER + "0,1,0.1\n1,2,0.9\n")
        report = self.root / "nested" / "receipt.json"
        cli = Path(__file__).resolve().parents[1] / "src" / "validate_submission.py"
        proc = subprocess.run([sys.executable, str(cli), "--sample", str(self.sample),
                               "--candidate", str(self.candidate), "--report", str(report)],
                              capture_output=True, text=True)
        self.assertNotEqual(proc.returncode, 0)
        self.assertEqual(json.loads(proc.stdout), json.loads(report.read_text(encoding="utf-8")))
        self.assertFalse(json.loads(proc.stdout)["all_checks_pass"])


if __name__ == "__main__":
    unittest.main()
