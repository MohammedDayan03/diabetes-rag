import csv
from pathlib import Path
import tempfile
import unittest

from cgm_integration.cgm_data import CGMDataError, read_cgm_csv, summarize_readings, summary_for_rag


class CGMDataTests(unittest.TestCase):
    def make_csv(self, rows):
        tmp = tempfile.NamedTemporaryFile(mode="w", newline="", suffix=".csv", delete=False, encoding="utf-8")
        writer = csv.DictWriter(tmp, fieldnames=["timestamp", "glucose", "unit", "patient_id"])
        writer.writeheader()
        writer.writerows(rows)
        tmp.close()
        self.addCleanup(lambda: Path(tmp.name).unlink(missing_ok=True))
        return tmp.name

    def test_mmol_conversion_and_sorting(self):
        path = self.make_csv([
            {"timestamp":"2026-01-01T00:05:00Z","glucose":"6.0","unit":"mmol/L","patient_id":"p1"},
            {"timestamp":"2026-01-01T00:00:00+00:00","glucose":"90","unit":"mg/dL","patient_id":"p1"},
        ])
        readings = read_cgm_csv(path, expected_patient_id="p1")
        self.assertEqual(readings[0].glucose_mg_dl, 90)
        self.assertAlmostEqual(readings[1].glucose_mg_dl, 108.1092, places=3)

    def test_rejects_naive_timestamp(self):
        path = self.make_csv([{"timestamp":"2026-01-01T00:00:00","glucose":"100","unit":"mg/dL","patient_id":"p1"}])
        with self.assertRaises(CGMDataError):
            read_cgm_csv(path)

    def test_rejects_patient_mismatch(self):
        path = self.make_csv([{"timestamp":"2026-01-01T00:00:00Z","glucose":"100","unit":"mg/dL","patient_id":"p2"}])
        with self.assertRaises(CGMDataError):
            read_cgm_csv(path, expected_patient_id="p1")

    def test_duplicate_timestamps_rejected(self):
        row = {"timestamp":"2026-01-01T00:00:00Z","glucose":"100","unit":"mg/dL","patient_id":"p1"}
        path = self.make_csv([row, row])
        with self.assertRaises(CGMDataError):
            read_cgm_csv(path)

    def test_summary_and_rag_serialization(self):
        path = self.make_csv([
            {"timestamp":"2026-01-01T00:00:00Z","glucose":"100","unit":"mg/dL","patient_id":"p1"},
            {"timestamp":"2026-01-01T00:05:00Z","glucose":"110","unit":"mg/dL","patient_id":"p1"},
            {"timestamp":"2026-01-01T00:40:00Z","glucose":"120","unit":"mg/dL","patient_id":"p1"},
        ])
        readings = read_cgm_csv(path)
        summary = summarize_readings(readings)
        self.assertEqual(summary["reading_count"], 3)
        self.assertEqual(summary["gaps_over_threshold"], 1)
        self.assertIn("not a diagnosis", summary_for_rag(summary))


if __name__ == "__main__":
    unittest.main()
