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
  computation, no fallback, no fabricated labels;
* completeness: ``compute_hit_and_precision`` must be given the EXPECTED
  question set (``required_question_ids``) — a pending question omitted from
  ``retrieved_by_question`` still blocks, and a reviewed question omitted
  from it raises instead of silently shrinking the denominators.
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


@unittest.skipUnless(REAL_ANNOTATIONS.exists()
                     and Path("evaluation_v2_output/results_per_case.json").exists(),
                     "v2 annotations not present")
class RealAnnotationFileTests(unittest.TestCase):
    """State of the run's annotation file AFTER the user's manual review.

    Q001-Q005 (patient_facts) stay ``not_applicable`` and must not block;
    Q006-Q012 carry the user's own human judgments (ANN-01,
    ``judgment_origin=human``) with exactly the five retrieved IDs each, so
    the gate is expected OPEN. Before that review this class asserted the
    closed gate — the gate *policy* itself is pinned by the synthetic tests
    above (pending blocks, NA opens, empty gold allowed). These tests only
    ever assert what the file actually contains; they never judge the
    annotations themselves.
    """

    @classmethod
    def setUpClass(cls):
        cls.rows = mr.load_csv(REAL_ANNOTATIONS)
        cls.gate = mr.retrieval_relevance_gate(cls.rows, ALL_QUESTIONS)
        payload = json.loads(Path(
            "evaluation_v2_output/results_per_case.json"
        ).read_text(encoding="utf-8"))
        cls.retrieved = {}
        for run in payload["runs"]:
            cls.retrieved.setdefault(run["question_id"],
                                     run["retrieved_passage_ids"])

    def test_patient_fact_questions_are_not_blocking(self):
        blocking = {q for q, _ in self.gate["blocking_questions"]}
        for q in PATIENT_FACT_QUESTIONS:
            self.assertNotIn(q, blocking)

    def test_gate_is_open_after_human_review(self):
        self.assertTrue(self.gate["computed"])
        self.assertEqual(self.gate["blocking_questions"], [])
        self.assertEqual(self.gate["n_not_applicable"], 5)
        self.assertEqual(self.gate["n_reviewed"], 7)

    def test_reviewed_rows_carry_human_provenance(self):
        by_q = {r["question_id"]: r for r in self.rows}
        for q in GUIDELINE_QUESTIONS:
            row = by_q[q]
            self.assertEqual(row["annotation_status"], "reviewed")
            self.assertEqual((row.get("annotation_source") or "").strip(),
                             "human_manual_review")
            self.assertEqual((row.get("annotator_id") or "").strip(), "ANN-01")
            self.assertTrue((row.get("annotated_at_utc") or "").strip())
            self.assertEqual((row.get("judgment_origin") or "").strip(),
                             "human")
            self.assertEqual((row.get("annotation_notes") or "").strip(), "")

    def test_no_annotation_ids_were_invented(self):
        # every written ID must be one of that question's retrieved top-5,
        # in the recorded order; patient-facts rows stay empty
        for row in self.rows:
            ids = [t for t in (row.get("relevant_passage_ids") or "").split(",")
                   if t]
            if row["question_id"] in PATIENT_FACT_QUESTIONS:
                self.assertEqual(ids, [], row["question_id"])
                continue
            self.assertEqual(ids, self.retrieved[row["question_id"]],
                             row["question_id"])

    def test_not_applicable_rows_unchanged_by_the_review(self):
        by_q = {r["question_id"]: r for r in self.rows}
        for q in PATIENT_FACT_QUESTIONS:
            row = by_q[q]
            self.assertEqual(row["annotation_status"], "not_applicable")
            self.assertEqual((row.get("relevant_passage_ids") or "").strip(), "")
            self.assertEqual((row.get("annotator_id") or "").strip(), "")
            self.assertEqual((row.get("judgment_origin") or "").strip(), "")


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


class ComputeCompletenessTests(unittest.TestCase):
    """A question may never be silently dropped from the metric denominators.

    Regression target: ``compute_hit_and_precision`` used to evaluate the
    gate on ``sorted(retrieved_by_question)`` only, so a pending question
    that was absent from the retrieval dict was never checked — and a
    reviewed question absent from the dict simply never scored. The
    required (expected) question set must be passed explicitly and drives
    both locks.
    """

    def test_pending_question_omitted_from_retrieval_still_blocks(self):
        annotations = [
            _row("Q001", "not_applicable"),
            _row("Q006", "pending_manual_annotation"),
        ]
        retrieved = {"Q001": ["P1", "P2", "P3", "P4", "P5"]}  # Q006 omitted
        with self.assertRaises(RuntimeError) as ctx:
            mr.compute_hit_and_precision(
                annotations, retrieved, k=5,
                required_question_ids=["Q001", "Q006"],
            )
        message = str(ctx.exception)
        self.assertIn("Q006", message)
        self.assertIn(mr.ANNOTATION_MISSING_MSG, message)

    def test_reviewed_question_omitted_from_retrieval_raises(self):
        annotations = [
            _row("Q006", "reviewed", "P1"),
            _row("Q007", "reviewed", "P2"),
        ]
        retrieved = {"Q006": ["P1", "P2", "P3", "P4", "P5"]}  # Q007 omitted
        with self.assertRaises(RuntimeError) as ctx:
            mr.compute_hit_and_precision(
                annotations, retrieved, k=5,
                required_question_ids=["Q006", "Q007"],
            )
        message = str(ctx.exception)
        self.assertIn("Q007", message)
        self.assertIn("omitted", message)

    def test_incomplete_annotation_set_blocks_even_with_full_retrieval(self):
        required = ALL_QUESTIONS                       # 12 expected questions
        annotations = [_row(q, "reviewed", "P1") for q in required if q != "Q012"]
        retrieved = {q: ["P1", "P2", "P3", "P4", "P5"] for q in required}
        with self.assertRaises(RuntimeError) as ctx:
            mr.compute_hit_and_precision(
                annotations, retrieved, k=5,
                required_question_ids=required,
            )
        self.assertIn(("Q012", "no_annotation_row"),
                      mr.retrieval_relevance_gate(
                          annotations, required)["blocking_questions"])
        self.assertIn("Q012", str(ctx.exception))

    def test_not_applicable_question_may_be_absent_from_retrieval(self):
        annotations = [
            _row("Q001", "not_applicable"),
            _row("Q006", "reviewed", "P1"),
        ]
        retrieved = {"Q006": ["P1", "P2", "P3", "P4", "P5"]}  # Q001 not needed
        result = mr.compute_hit_and_precision(
            annotations, retrieved, k=5,
            required_question_ids=["Q001", "Q006"],
        )
        self.assertTrue(result["computed"])
        self.assertEqual(result["excluded_not_applicable"], ["Q001"])
        self.assertEqual(result["n_questions"], 1)
        self.assertEqual(result["hit_at_k"], 1.0)
        self.assertEqual(result["precision_at_k"], 0.2)
        self.assertAlmostEqual(result["recall_at_k"], 1.0)

    def test_reviewed_zero_relevant_still_scores_in_complete_set(self):
        annotations = [
            _row("Q006", "reviewed", ""),       # legitimate empty gold set
            _row("Q007", "reviewed", "P1"),
        ]
        retrieved = {
            "Q006": ["P1", "P2", "P3", "P4", "P5"],
            "Q007": ["P1", "P2", "P3", "P4", "P5"],
        }
        result = mr.compute_hit_and_precision(
            annotations, retrieved, k=5,
            required_question_ids=["Q006", "Q007"],
        )
        self.assertEqual(result["n_questions"], 2)
        self.assertEqual(result["hit_at_k_count"], "1/2")
        self.assertEqual(result["empty_relevance_question_ids"], ["Q006"])
        self.assertEqual(result["recall_undefined_question_ids"], ["Q006"])

    def test_retrieved_key_outside_required_set_raises(self):
        annotations = [_row("Q006", "reviewed", "P1")]
        retrieved = {
            "Q006": ["P1", "P2", "P3", "P4", "P5"],
            "Q099": ["P1", "P2", "P3", "P4", "P5"],   # not an expected ID
        }
        with self.assertRaises(RuntimeError) as ctx:
            mr.compute_hit_and_precision(
                annotations, retrieved, k=5,
                required_question_ids=["Q006"],
            )
        self.assertIn("Q099", str(ctx.exception))

    def test_result_records_required_set_and_source(self):
        annotations = [
            _row("Q001", "not_applicable"),
            _row("Q006", "reviewed", "P1"),
        ]
        retrieved = {"Q006": ["P1", "P2", "P3", "P4", "P5"]}
        result = mr.compute_hit_and_precision(
            annotations, retrieved, k=5,
            required_question_ids=["Q001", "Q006"],
        )
        self.assertEqual(result["required_question_ids"], ["Q001", "Q006"])
        self.assertEqual(result["required_source"], "caller_supplied")
        self.assertEqual(result["n_required"], 2)
        self.assertEqual(result["missing_retrieved_question_ids"], [])

    def test_default_source_is_the_inferred_fallback(self):
        annotations = [_row("Q006", "reviewed", "P1")]
        retrieved = {"Q006": ["P1", "P2", "P3", "P4", "P5"]}
        result = mr.compute_hit_and_precision(annotations, retrieved, k=5)
        self.assertEqual(result["required_source"],
                         "inferred_from_annotations_and_retrieval")
        self.assertEqual(result["required_question_ids"], ["Q006"])

    @unittest.skipUnless(REAL_ANNOTATIONS.exists()
                         and Path("evaluation_v2_output/results_per_case.json").exists(),
                         "v2 run outputs not present")
    def test_real_incomplete_annotation_set_blocks_end_to_end(self):
        """A real file missing ONE expected question must still raise.

        State-independent: the real annotations may be complete or pending —
        here one row is dropped from a copy so the required set can never be
        satisfied, proving an incomplete question set blocks instead of
        silently scoring the remaining subset.
        """
        rows = mr.load_csv(REAL_ANNOTATIONS)
        payload = json.loads(Path(
            "evaluation_v2_output/results_per_case.json"
        ).read_text(encoding="utf-8"))
        required = sorted({r["question_id"] for r in payload["runs"]})
        incomplete = [r for r in rows if r["question_id"] != "Q012"]
        retrieved = {
            q: ["P1", "P2", "P3", "P4", "P5"] for q in required
        }
        with self.assertRaises(RuntimeError):
            mr.compute_hit_and_precision(
                incomplete, retrieved, k=5, required_question_ids=required
            )


if __name__ == "__main__":
    unittest.main()
