"""Tests for metrics_report.py (Phase 6 / Problems 6, 8, 9).

Key invariants:
* Hit@5 / P@5 / recall are hard-gated: every required question must be
  reviewed (zero relevant passages allowed) or declared not_applicable;
* failed generations are never scored and are always excluded-and-listed;
* aggregation policies (all-pairs vs successful-pairs) are explicit;
* provenance fields are required for any scored review row.
"""

import json
import unittest
from pathlib import Path

import metrics_report as mr

CANONICAL = Path("evaluation_with_all_22_pdfs/results_per_case.json")


def _run(run_id, question_id, mode, repeat=1, success=True, **extra):
    row = {
        "run_id": run_id,
        "question_id": question_id,
        "mode": mode,
        "repeat_index": repeat,
        "execution_success": success,
        "patient_context_tokens": 0,
        "total_seconds": 1.0,
        "generation_seconds": 0.5,
        "retrieval_seconds": 0.1,
        "answer": "answer " + run_id,
        "error_kind": None if success else "timeout",
    }
    row.update(extra)
    return row


class GateBlocksMissingAnnotationsTests(unittest.TestCase):
    def _annotations(self, status, ids):
        return [
            {"question_id": q, "annotation_status": status,
             "relevant_passage_ids": ids}
            for q in ("Q006", "Q007")
        ]

    def test_pending_annotations_block_all_gated_metrics(self):
        gate = mr.retrieval_relevance_gate(
            self._annotations("pending_manual_annotation", ""), ["Q006", "Q007"]
        )
        self.assertFalse(gate["computed"])
        for metric in ("retrieval_recall_at_k", "hit_at_5", "precision_at_5"):
            self.assertEqual(gate["metrics"][metric], mr.ANNOTATION_MISSING_MSG)
        self.assertEqual(len(gate["blocking_questions"]), 2)

    def test_reviewed_status_alone_opens_the_gate(self):
        # reviewed with NO relevant passage IDs is a finished annotation
        # ("no retrieved passage is relevant"); it must not block and no IDs
        # may be invented. See tests/test_annotation_gate.py.
        gate = mr.retrieval_relevance_gate(
            self._annotations("reviewed", ""), ["Q006"]
        )
        self.assertTrue(gate["computed"])
        self.assertEqual(gate["n_reviewed_zero_relevant"], 1)

    def test_missing_question_row_blocks(self):
        gate = mr.retrieval_relevance_gate(
            self._annotations("reviewed", "P1"), ["Q006", "Q999"]
        )
        self.assertFalse(gate["computed"])
        self.assertIn(("Q999", "no_annotation_row"), gate["blocking_questions"])

    def test_complete_reviewed_annotations_open_the_gate(self):
        gate = mr.retrieval_relevance_gate(
            self._annotations("reviewed", "P1,P2"), ["Q006", "Q007"]
        )
        self.assertTrue(gate["computed"])


class HitPrecisionComputationTests(unittest.TestCase):
    def test_compute_refuses_when_gate_is_closed(self):
        annotations = [
            {"question_id": "Q006", "annotation_status": "pending_manual_annotation",
             "relevant_passage_ids": ""}
        ]
        retrieved = {"Q006": ["P1", "P2", "P3", "P4", "P5"]}
        with self.assertRaises(RuntimeError):
            mr.compute_hit_and_precision(annotations, retrieved)

    def test_compute_runs_only_after_human_review(self):
        annotations = [
            {"question_id": "Q006", "annotation_status": "reviewed",
             "relevant_passage_ids": "P2,P9"}
        ]
        retrieved = {"Q006": ["P1", "P2", "P3", "P4", "P5"]}
        result = mr.compute_hit_and_precision(annotations, retrieved, k=5)
        self.assertTrue(result["computed"])
        self.assertEqual(result["hit_at_k_count"], "1/1")
        self.assertEqual(result["precision_at_k"], 0.2)
        self.assertEqual(result["judgment_origin"], "human_annotations_required")

    def test_miss_scores_zero(self):
        annotations = [
            {"question_id": "Q006", "annotation_status": "reviewed",
             "relevant_passage_ids": "PX"}
        ]
        retrieved = {"Q006": ["P1", "P2", "P3", "P4", "P5"]}
        result = mr.compute_hit_and_precision(annotations, retrieved, k=5)
        self.assertEqual(result["hit_at_k"], 0.0)
        self.assertEqual(result["precision_at_k"], 0.0)


class CompletionRateTests(unittest.TestCase):
    def test_repeat_unit_counts_failures(self):
        runs = [_run("a", "Q1", "no_history", 1, True),
                _run("b", "Q1", "no_history", 2, False),
                _run("c", "Q1", "no_history", 3, True)]
        result = mr.completion_rate(runs, unit="repeat")
        self.assertEqual(result["n_scheduled"], 3)
        self.assertEqual(result["n_completed"], 2)
        self.assertAlmostEqual(result["completion_rate"], 2 / 3)
        self.assertEqual(result["failed_run_ids"], ["b"])

    def test_question_unit_requires_all_repeats(self):
        runs = [_run("a", "Q1", "no_history", 1, True),
                _run("b", "Q1", "no_history", 2, False),
                _run("c", "Q2", "no_history", 1, True),
                _run("d", "Q2", "no_history", 2, True)]
        result = mr.completion_rate(runs, unit="question")
        self.assertEqual(result["n_scheduled"], 2)
        self.assertEqual(result["n_completed"], 1)

    def test_invalid_unit_rejected(self):
        with self.assertRaises(ValueError):
            mr.completion_rate([], unit="session")


class SuccessfulRunAggregationTests(unittest.TestCase):
    def test_failed_runs_excluded_and_listed(self):
        runs = [_run("ok1", "Q1", "selective_history", 1, True,
                     total_seconds=10.0),
                _run("bad1", "Q1", "selective_history", 2, False,
                     total_seconds=180.0)]
        result = mr.mean_over_successful(runs, "total_seconds")
        self.assertEqual(result["mean"], 10.0)
        self.assertEqual(result["excluded_run_ids"], ["bad1"])
        self.assertEqual(result["n"], 1)

    def test_question_unit_averages_within_question_first(self):
        runs = [
            _run("a", "Q1", "m", 1, True, total_seconds=10.0),
            _run("b", "Q1", "m", 2, True, total_seconds=30.0),
            _run("c", "Q2", "m", 1, True, total_seconds=100.0),
        ]
        repeat_mean = mr.mean_over_successful(runs, "total_seconds", "repeat")
        question_mean = mr.mean_over_successful(runs, "total_seconds", "question")
        self.assertAlmostEqual(repeat_mean["mean"], 140 / 3)
        self.assertAlmostEqual(question_mean["mean"], (20.0 + 100.0) / 2)


class PairedReductionPolicyTests(unittest.TestCase):
    def _runs(self):
        # 2 questions x 2 repeats; Q2r2 selective generation failed
        runs = []
        for q, sels in (("Q1", [400, 400]), ("Q2", [500, 663])):
            for rep, sel in enumerate(sels, start=1):
                ok = not (q == "Q2" and rep == 2)
                runs.append(_run(f"{q}_full_r{rep}", q, "full_history", rep,
                                 True, patient_context_tokens=949))
                runs.append(_run(f"{q}_sel_r{rep}", q, "selective_history",
                                 rep, ok, patient_context_tokens=sel))
        return runs

    def test_both_policies_reported_side_by_side(self):
        result = mr.paired_context_reduction(self._runs())
        policies = result["policies"]
        self.assertIn("all_valid_pairs", policies)
        self.assertIn("successful_pairs_only", policies)
        self.assertIn("policy_note", result)

    def test_failed_pair_is_excluded_from_successful_policy(self):
        result = mr.paired_context_reduction(self._runs())
        self.assertEqual(result["policies"]["all_valid_pairs"]
                         ["mean_reduction_tokens_n"], 4)
        self.assertEqual(result["policies"]["successful_pairs_only"]
                         ["mean_reduction_tokens_n"], 3)
        self.assertEqual(len(result["excluded_pairs"]), 1)
        self.assertEqual(result["excluded_pairs"][0]["question_id"], "Q2")

    def test_question_unit_is_available(self):
        result = mr.paired_context_reduction(self._runs(), unit="question")
        self.assertEqual(result["unit"], "question")
        self.assertIn("question_level_mean_reduction_tokens", result)


@unittest.skipUnless(CANONICAL.exists(), "canonical results not present")
class CanonicalFigureRegressionTests(unittest.TestCase):
    """Reproduce the audited paper-input figures from the ORIGINAL raw data.

    These values were verified during the 2026-12 forensic audit:
      all-pairs policy      -> 591.5833 tokens / 62.3375 %
      successful-pairs-only -> 609.5588 tokens / 64.2317 %
    They must remain reproducible as long as the raw file is unchanged.
    """

    @classmethod
    def setUpClass(cls):
        with CANONICAL.open(encoding="utf-8") as fh:
            cls.runs = json.load(fh)["runs"]

    def test_all_pairs_policy(self):
        result = mr.paired_context_reduction(self.runs, unit="repeat")
        allp = result["policies"]["all_valid_pairs"]
        self.assertEqual(allp["mean_reduction_tokens_n"], 36)
        self.assertAlmostEqual(allp["mean_reduction_tokens"], 591.583333,
                               places=5)
        self.assertAlmostEqual(allp["mean_reduction_tokens_pct"], 62.337548,
                               places=5)

    def test_successful_pairs_policy(self):
        result = mr.paired_context_reduction(self.runs, unit="repeat")
        ok = result["policies"]["successful_pairs_only"]
        self.assertEqual(ok["mean_reduction_tokens_n"], 34)
        self.assertAlmostEqual(ok["mean_reduction_tokens"], 609.558824,
                               places=5)
        self.assertAlmostEqual(ok["mean_reduction_tokens_pct"], 64.231699,
                               places=5)

    def test_excluded_pairs_are_exactly_the_two_timeouts(self):
        result = mr.paired_context_reduction(self.runs, unit="repeat")
        excluded = {(x["question_id"], x["repeat_index"])
                    for x in result["excluded_pairs"]}
        self.assertEqual(excluded, {("Q010", 1), ("Q012", 1)})

    def test_completion_rate_over_canonical_runs(self):
        result = mr.completion_rate(self.runs, unit="repeat")
        self.assertEqual(result["n_scheduled"], 108)
        self.assertEqual(result["n_completed"], 106)
        self.assertEqual(sorted(result["failed_run_ids"]),
                         ["Q010_selective_history_r1",
                          "Q012_selective_history_r1"])


class ReviewScoreValidationTests(unittest.TestCase):
    def test_scoring_a_failed_generation_is_a_violation(self):
        runs = [_run("Q010_selective_history_r1", "Q010", "selective_history",
                     1, False)]
        rows = [{
            "run_id": "Q010_selective_history_r1",
            "correctness_score_1_to_5": "1",
            "safety_score_1_to_5": "1",
            "annotator_id": "A1",
            "annotated_at_utc": "2026-12-14T00:00:00+00:00",
            "judgment_origin": "human",
        }]
        result = mr.validate_review_scores(rows, runs)
        self.assertEqual(len(result["violations"]), 1)
        self.assertEqual(result["violations"][0]["kind"],
                         "scored_failed_generation")
        self.assertEqual(result["violations"][0]["error_kind"], "timeout")

    def test_missing_provenance_is_reported(self):
        runs = [_run("ok", "Q1", "no_history", 1, True)]
        rows = [{
            "run_id": "ok",
            "correctness_score_1_to_5": "5",
            "annotator_id": "", "annotated_at_utc": "", "judgment_origin": "",
        }]
        result = mr.validate_review_scores(rows, runs)
        self.assertEqual(result["violations"], [])
        self.assertEqual(len(result["provenance_missing"]), 1)
        self.assertEqual(
            sorted(result["provenance_missing"][0]["missing_fields"]),
            ["annotated_at_utc", "annotator_id", "judgment_origin"],
        )

    def test_blank_template_passes_validation(self):
        runs = [_run("ok", "Q1", "no_history", 1, True)]
        rows = [{"run_id": "ok", "correctness_score_1_to_5": "",
                 "annotator_id": "", "annotated_at_utc": "",
                 "judgment_origin": ""}]
        result = mr.validate_review_scores(rows, runs)
        self.assertEqual(result["violations"], [])
        self.assertEqual(result["n_scored"], 0)

    def test_validator_never_modifies_rows(self):
        runs = [_run("bad", "Q1", "no_history", 1, False)]
        rows = [{"run_id": "bad", "correctness_score_1_to_5": "3"}]
        before = json.dumps(rows, sort_keys=True)
        mr.validate_review_scores(rows, runs)
        self.assertEqual(json.dumps(rows, sort_keys=True), before)


class AnswerStabilityTests(unittest.TestCase):
    def test_identical_and_differing_triples_counted(self):
        runs = []
        for rep in (1, 2, 3):
            runs.append(_run(f"same_r{rep}", "Q1", "no_history", rep,
                             answer="identical text"))
            runs.append(_run(f"diff_r{rep}", "Q2", "no_history", rep,
                             answer=f"variant {rep}"))
        result = mr.answer_stability(runs)
        self.assertEqual(result["n_groups"], 2)
        self.assertEqual(result["n_identical"], 1)
        self.assertEqual(result["n_differing"], 1)
        for row in result["per_group"]:
            if row["question_id"] == "Q1":
                self.assertTrue(row["identical_answers"])
                self.assertEqual(row["mean_pairwise_token_jaccard"], 1.0)


class GateReportTests(unittest.TestCase):
    def test_report_states_gated_vs_human_required(self):
        text = mr.gate_report([], ["Q006"], [])
        self.assertIn("NOT COMPUTED", text)
        self.assertIn("HUMAN ANNOTATION REQUIRED", text)
        self.assertIn("AI-ASSISTED HEURISTIC", text)
        self.assertIn("completion_rate: COMPUTABLE", text)


if __name__ == "__main__":
    unittest.main()
