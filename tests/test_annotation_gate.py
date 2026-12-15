"""Tests for the reconciled retrieval-annotation gate (Task 2).

Policy under test (docs/annotation_workflow.md, docs/experiment_protocol.md):

* ``not_applicable`` rows (patient-facts questions Q001–Q005) do NOT block
  Hit@5 / P@5 / recall and are excluded from every retrieval-metric
  denominator — they are not "guideline retrieval" questions;
* a ``reviewed`` row with ZERO relevant passage IDs (or only ``NA`` tokens)
  is a finished annotation — "no retrieved passage is relevant" — so the gate
  opens and NO passage IDs are invented;
* metric definitions for an empty relevance set: Hit@5 = 0, P@5 = 0/k, and
  recall is undefined (0/0) — excluded from the recall mean and listed by ID;
* ``pending_manual_annotation`` / missing rows still block: no partial
  computation, no fallback, no fabricated labels.
"""

import json
import unittest
from pathlib import Path

import metrics_report as mr
import evaluation_runner as er

REAL_ANNOTATIONS = Path("evaluation_v2_output/relevance_annotations.csv")
ALL_QUESTIONS = ["Q{:03d}".format(i) for i in range(1, 13)]
PATIENT_FACT_QUESTIONS = ALL_QUESTIONS[:5]      # Q001-Q005
GUIDELINE_QUESTIONS = ALL_QUESTIONS[5:]         # Q006-Q012


def _row(question_id, status, ids=""):
    return {
        "question_id": question_id,
        "annotation_status": status,
        "relevant_passage_ids": ids,
    }


class GateNotApplicableTests(unittest.TestCase):
    def test_not_applicable_does_not_block(self):
        gate = mr.retrieval_relevance_gate(
            [_row("Q001", "not_applicable")], ["Q001"]
        )
        self.assertTrue(gate["computed"])
        self.assertEqual(gate["blocking_questions"], [])

    def test_pending_still_blocks_alongside_not_applicable(self):
        gate = mr.retrieval_relevance_gate(
            [_row("Q001", "not_applicable"),
             _row("Q006", "pending_manual_annotation")],
            ["Q001", "Q006"],
        )
        self.assertFalse(gate["computed"])
        self.assertEqual(gate["blocking_questions"],
                         [("Q006", "status=pending_manual_annotation")])

    def test_reviewed_blank_ids_open_the_gate(self):
        # reviewed + no relevant passages = a legitimate finished annotation
        gate = mr.retrieval_relevance_gate(
            [_row("Q006", "reviewed", "")], ["Q006"]
        )
        self.assertTrue(gate["computed"])
        self.assertEqual(gate["n_reviewed_zero_relevant"], 1)

    def test_na_tokens_are_markers_not_passage_ids(self):
        gate = mr.retrieval_relevance_gate(
            [_row("Q006", "reviewed", "NA, n/a")], ["Q006"]
        )
        self.assertTrue(gate["computed"])
        self.assertEqual(gate["n_reviewed_zero_relevant"], 1)
        self.assertEqual(mr._relevant_ids(_row("Q006", "reviewed", "NA, n/a")),
                         [])

    def test_na_tokens_do_not_hide_real_ids(self):
        self.assertEqual(
            mr._relevant_ids(_row("Q006", "reviewed", "P1, NA, P2")),
            ["P1", "P2"],
        )

    def test_missing_row_and_unknown_status_still_block(self):
        gate = mr.retrieval_relevance_gate(
            [_row("Q006", "in_progress")], ["Q006", "Q999"]
        )
        self.assertFalse(gate["computed"])
        self.assertIn(("Q006", "status=in_progress"), gate["blocking_questions"])
        self.assertIn(("Q999", "no_annotation_row"), gate["blocking_questions"])

    def test_counts_are_reported_when_open(self):
        gate = mr.retrieval_relevance_gate(
            [_row("Q001", "not_applicable"),
             _row("Q006", "reviewed", "P1"),
             _row("Q007", "reviewed", "")],
            ["Q001", "Q006", "Q007"],
        )
        self.assertTrue(gate["computed"])
        self.assertEqual(gate["n_not_applicable"], 1)
        self.assertEqual(gate["n_reviewed"], 2)
        self.assertEqual(gate["n_reviewed_zero_relevant"], 1)


@unittest.skipUnless(REAL_ANNOTATIONS.exists(), "v2 annotations not present")
class RealAnnotationFileTests(unittest.TestCase):
    """Q001-Q005 (patient_facts) are declared not_applicable in the run's
    annotation file; they must not block guideline retrieval metrics."""

    @classmethod
    def setUpClass(cls):
        cls.rows = mr.load_csv(REAL_ANNOTATIONS)
        cls.gate = mr.retrieval_relevance_gate(cls.rows, ALL_QUESTIONS)

    def test_patient_fact_questions_are_not_blocking(self):
        blocking = {q for q, _ in self.gate["blocking_questions"]}
        for q in PATIENT_FACT_QUESTIONS:
            self.assertNotIn(q, blocking)

    def test_pending_guideline_questions_still_block(self):
        blocking = {q for q, _ in self.gate["blocking_questions"]}
        for q in GUIDELINE_QUESTIONS:
            self.assertIn(q, blocking)

    def test_gate_remains_closed_until_reviewed(self):
        self.assertFalse(self.gate["computed"])
        self.assertEqual(self.gate["n_not_applicable"], 5)

    def test_no_annotation_ids_were_invented(self):
        for row in self.rows:
            self.assertEqual((row.get("relevant_passage_ids") or "").strip(),
                             "")


class ComputeExclusionTests(unittest.TestCase):
    def test_not_applicable_excluded_from_denominators(self):
        annotations = [
            _row("Q001", "not_applicable"),
            _row("Q006", "reviewed", "P2,P9"),
        ]
        retrieved = {
            "Q001": ["P1", "P2", "P3", "P4", "P5"],
            "Q006": ["P1", "P2", "P3", "P4", "P5"],
        }
        result = mr.compute_hit_and_precision(annotations, retrieved, k=5)
        self.assertTrue(result["computed"])
        self.assertEqual(result["excluded_not_applicable"], ["Q001"])
        self.assertEqual(result["n_questions"], 1)      # Q006 only
        self.assertEqual(result["hit_at_k_count"], "1/1")
        self.assertEqual(result["hit_at_k"], 1.0)
        self.assertEqual(result["precision_at_k"], 0.2)
        self.assertAlmostEqual(result["recall_at_k"], 0.5)  # 1 of {P2,P9}

    def test_empty_relevance_set_scores_hit_zero_precision_zero(self):
        annotations = [_row("Q006", "reviewed", "")]
        retrieved = {"Q006": ["P1", "P2", "P3", "P4", "P5"]}
        result = mr.compute_hit_and_precision(annotations, retrieved, k=5)
        self.assertEqual(result["n_questions"], 1)
        self.assertEqual(result["hit_at_k"], 0.0)
        self.assertEqual(result["precision_at_k"], 0.0)
        # recall is 0/0 -> undefined, excluded from the mean, ID listed
        self.assertIsNone(result["recall_at_k"])
        self.assertEqual(result["recall_at_k_n"], 0)
        self.assertEqual(result["recall_undefined_question_ids"], ["Q006"])
        self.assertEqual(result["empty_relevance_question_ids"], ["Q006"])

    def test_empty_set_counts_for_hit_but_not_for_recall(self):
        annotations = [
            _row("Q006", "reviewed", ""),          # empty gold
            _row("Q007", "reviewed", "P1"),        # gold found in top-5
        ]
        retrieved = {
            "Q006": ["P1", "P2", "P3", "P4", "P5"],
            "Q007": ["P1", "P2", "P3", "P4", "P5"],
        }
        result = mr.compute_hit_and_precision(annotations, retrieved, k=5)
        self.assertEqual(result["n_questions"], 2)
        self.assertEqual(result["hit_at_k_count"], "1/2")   # Q006 miss, Q007 hit
        self.assertEqual(result["precision_at_k"], 0.1)     # (0 + 1/5) / 2
        self.assertEqual(result["recall_at_k_n"], 1)        # only Q007 defined
        self.assertEqual(result["recall_at_k"], 1.0)
        self.assertEqual(result["recall_undefined_question_ids"], ["Q006"])

    def test_all_not_applicable_reports_no_scoring_reason(self):
        annotations = [_row("Q001", "not_applicable")]
        result = mr.compute_hit_and_precision(
            annotations, {"Q001": ["P1", "P2", "P3", "P4", "P5"]}, k=5
        )
        self.assertTrue(result["computed"])
        self.assertEqual(result["n_questions"], 0)
        self.assertIsNone(result["hit_at_k"])
        self.assertIsNone(result["precision_at_k"])
        self.assertIsNone(result["recall_at_k"])
        self.assertEqual(result["reason"], "no_applicable_questions_to_score")
        self.assertEqual(result["excluded_not_applicable"], ["Q001"])

    def test_compute_never_writes_into_annotation_rows(self):
        annotations = [_row("Q006", "reviewed", "")]
        before = json.dumps(annotations, sort_keys=True)
        mr.compute_hit_and_precision(
            annotations, {"Q006": ["P1", "P2", "P3", "P4", "P5"]}, k=5
        )
        self.assertEqual(json.dumps(annotations, sort_keys=True), before)

    def test_compute_still_refuses_pending_annotations(self):
        with self.assertRaises(RuntimeError):
            mr.compute_hit_and_precision(
                [_row("Q006", "pending_manual_annotation")],
                {"Q006": ["P1"]},
            )


class RecallAnnotationStatusTests(unittest.TestCase):
    """evaluation_runner's recall status must agree with the new gate."""

    def test_reviewed_with_empty_ids_counts_as_completed(self):
        annotations = {"Q006": _row("Q006", "reviewed", "")}
        status = er._recall_annotation_status(annotations, ["Q006"])
        self.assertEqual(status, "completed_from_researcher_annotations")

    def test_not_applicable_questions_are_not_applicable_here(self):
        annotations = {
            "Q001": _row("Q001", "not_applicable"),
            "Q006": _row("Q006", "reviewed", "P1"),
        }
        status = er._recall_annotation_status(annotations, ["Q001", "Q006"])
        self.assertEqual(status, "completed_from_researcher_annotations")

    def test_pending_keeps_status_pending(self):
        annotations = {"Q006": _row("Q006", "pending_manual_annotation")}
        status = er._recall_annotation_status(annotations, ["Q006"])
        self.assertEqual(status, "pending_manual_passage_annotations")

    def test_recall_is_none_for_empty_relevance_set(self):
        annotation = _row("Q006", "reviewed", "")
        self.assertIsNone(er._recall_at_k(["P1", "P2"], annotation))

    def test_recall_is_none_for_not_applicable(self):
        annotation = _row("Q001", "not_applicable", "")
        self.assertIsNone(er._recall_at_k(["P1", "P2"], annotation))

    def test_recall_defined_for_nonempty_gold(self):
        annotation = _row("Q006", "reviewed", "P1,P9")
        self.assertEqual(er._recall_at_k(["P1", "P2"], annotation), 0.5)


class GateReportTests(unittest.TestCase):
    def test_open_gate_report_shows_breakdown(self):
        annotations = [
            _row("Q001", "not_applicable"),
            _row("Q006", "reviewed", ""),
        ]
        text = mr.gate_report(annotations, ["Q001", "Q006"], [])
        self.assertIn("COMPUTABLE", text)
        self.assertIn("gate breakdown: 1 reviewed, 1 not_applicable", text)
        self.assertIn("1 reviewed with zero relevant passages", text)

    def test_closed_gate_report_has_no_breakdown(self):
        text = mr.gate_report([_row("Q006", "pending_manual_annotation")],
                              ["Q006"], [])
        self.assertIn("NOT COMPUTED", text)
        self.assertNotIn("gate breakdown", text)


if __name__ == "__main__":
    unittest.main()
