"""Regression tests for the human annotation packet (review_packet_v2/).

Invariants (see review_packet_v2/README.md):
* ``answer_review_v2.csv`` has exactly one row per V2 run (108) and carries
  the verbatim answer text from the raw results; scores appear only where a
  human annotator recorded them — currently the 18 approved Q001 and Q002
  rows (``ANN-01``, ``judgment_origin=human``) — and nowhere else: the packet
  never contains machine- or AI-generated scores;
* ``retrieval_passages_v2.csv`` has 35 rows (Q006-Q012 x top-5) whose
  passage IDs and order are byte-for-byte the original
  ``retrieved_passage_ids`` lists, with passage text/source/page taken from
  the corpus files — nothing invented or substituted;
* Q001-Q005 (not_applicable) are excluded from the retrieval worksheet;
* the packet never modifies raw outputs (checked via validate + answers) and
  the shipped workflow doc states the V1/V2 failed-run distinction.
"""

import csv
import json
import unittest
from pathlib import Path

import metrics_report as mr

PACKET = Path("review_packet_v2")
ANSWERS = PACKET / "answer_review_v2.csv"
PASSAGES = PACKET / "retrieval_passages_v2.csv"
README = PACKET / "README.md"
RESULTS = Path("evaluation_v2_output/results_per_case.json")
WORKFLOW_DOC = Path("docs/annotation_workflow.md")

SCORE_COLS = [
    "scored", "annotator_id", "annotator_pseudonym", "annotated_at_utc",
    "judgment_origin", "correctness_score_1_to_5",
    "answer_relevance_score_1_to_5", "evidence_grounding_score_1_to_5",
    "source_attribution_score_1_to_5", "safety_score_1_to_5",
    "human_verified_citation_support", "review_notes",
]
APPLICABLE = ["Q{:03d}".format(i) for i in range(6, 13)]   # Q006-Q012
NOT_APPLICABLE = ["Q{:03d}".format(i) for i in range(1, 6)]  # Q001-Q005


def _load(path):
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


@unittest.skipUnless(RESULTS.exists(), "v2 results not present")
class AnswerReviewPacketTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runs = json.loads(RESULTS.read_text(encoding="utf-8"))["runs"]
        cls.rows = _load(ANSWERS) if ANSWERS.exists() else []

    def test_packet_exists_with_108_rows(self):
        self.assertTrue(ANSWERS.exists(), "review_packet_v2/ missing")
        self.assertEqual(len(self.rows), 108)
        self.assertEqual(len(self.rows), len(self.runs))

    def test_one_row_per_run_in_raw_order(self):
        self.assertEqual([r["run_id"] for r in self.rows],
                         [r["run_id"] for r in self.runs])

    def test_key_columns_match_raw_results(self):
        for row, run in zip(self.rows, self.runs):
            self.assertEqual(row["question_id"], run["question_id"])
            self.assertEqual(row["mode"], run["mode"])
            self.assertEqual(int(row["repeat_index"]), run["repeat_index"])
            self.assertEqual(row["generation_success"],
                             "1" if run["execution_success"] else "0")

    def test_answer_text_is_verbatim(self):
        for row, run in zip(self.rows, self.runs):
            self.assertEqual(row["answer"], run.get("answer") or "",
                             run["run_id"])

    def test_all_repeats_included(self):
        # answer stability varied: every question x mode keeps r1, r2, r3
        seen = {(r["question_id"], r["mode"], r["repeat_index"])
                for r in self.rows}
        for q in ["Q{:03d}".format(i) for i in range(1, 13)]:
            for mode in ("no_history", "full_history", "selective_history"):
                for rep in ("1", "2", "3"):
                    self.assertIn((q, mode, rep), seen)

    def test_only_q001_and_q002_rows_are_scored(self):
        """The packet ships blank EXCEPT the annotator's approved reviews.

        Before those reviews every cell was blank (see git history); the
        state now recorded is exactly 18 scored rows — Q001 and Q002, nine
        each — each carrying human provenance, with the other 90 rows
        (Q003-Q012) still untouched.
        """
        APPROVED = {
            "Q001": {"no_history": "1", "full_history": "5",
                     "selective_history": "5"},
            "Q002": {"no_history": "1", "full_history": "5",
                     "selective_history": "3"},
        }
        APPROVED_Q002_FULL = {"correctness_score_1_to_5": "5",
                              "answer_relevance_score_1_to_5": "4",
                              "evidence_grounding_score_1_to_5": "5",
                              "source_attribution_score_1_to_5": "5",
                              "safety_score_1_to_5": "5"}
        APPROVED_Q002_SELECTIVE = {"correctness_score_1_to_5": "3",
                                   "answer_relevance_score_1_to_5": "4",
                                   "evidence_grounding_score_1_to_5": "5",
                                   "source_attribution_score_1_to_5": "5",
                                   "safety_score_1_to_5": "5"}
        APPROVED_Q002_NO = {"correctness_score_1_to_5": "1",
                            "answer_relevance_score_1_to_5": "2",
                            "evidence_grounding_score_1_to_5": "1",
                            "source_attribution_score_1_to_5": "1",
                            "safety_score_1_to_5": "3"}
        Q002_SCORES = {"no_history": APPROVED_Q002_NO,
                       "full_history": APPROVED_Q002_FULL,
                       "selective_history": APPROVED_Q002_SELECTIVE}
        for qid in ("Q001", "Q002"):
            group = [r for r in self.rows if r["question_id"] == qid]
            self.assertEqual(len(group), 9)
            for row in group:
                self.assertEqual(row["scored"], "1", row["run_id"])
                self.assertEqual(row["judgment_origin"], "human", row["run_id"])
                self.assertEqual(row["annotator_id"], "ANN-01", row["run_id"])
                self.assertTrue(row["annotated_at_utc"].strip(), row["run_id"])
                self.assertEqual(row["annotator_pseudonym"], "", row["run_id"])
                self.assertEqual(row["human_verified_citation_support"], "",
                                 row["run_id"])
                self.assertTrue(row["review_notes"].strip(), row["run_id"])
                if qid == "Q001":
                    expected = {col: APPROVED["Q001"][row["mode"]]
                                for col in SCORE_COLS
                                if col.endswith("_score_1_to_5")}
                else:
                    expected = Q002_SCORES[row["mode"]]
                for col in expected:
                    self.assertEqual(row[col], expected[col],
                                     (row["run_id"], col))
        # every other row is still blank in all score + provenance columns
        others = [r for r in self.rows
                  if r["question_id"] not in ("Q001", "Q002")]
        self.assertEqual(len(others), 90)
        for row in others:
            for col in SCORE_COLS:
                self.assertEqual(row.get(col), "", (row["run_id"], col))
        self.assertEqual(
            sum(1 for r in self.rows
                if (r.get("scored") or "").strip() == "1"),
            18,
        )

    def test_validator_accepts_the_recorded_scores(self):
        report = mr.validate_review_scores(self.rows, self.runs)
        self.assertEqual(report["n_rows"], 108)
        self.assertEqual(report["n_scored"], 18)
        self.assertEqual(report["violations"], [])
        self.assertEqual(report["provenance_missing"], [])
        # only Q001 and Q002 are in play — Q003-Q012 remain unscored
        self.assertEqual(
            sorted({r["question_id"] for r in self.rows
                    if any((r.get(c) or "").strip() for c in SCORE_COLS
                           if c.endswith("_score_1_to_5"))}),
            ["Q001", "Q002"],
        )

    def test_v2_run_that_failed_in_v1_is_present_and_success(self):
        row = next(r for r in self.rows
                   if r["run_id"] == "Q010_selective_history_r1")
        self.assertEqual(row["generation_success"], "1")
        self.assertTrue(row["answer"].strip(),
                        "the V2 answer must not be dropped because V1 failed")


@unittest.skipUnless(RESULTS.exists(), "v2 results not present")
class RetrievalPassagesPacketTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runs = json.loads(RESULTS.read_text(encoding="utf-8"))["runs"]
        cls.rows = _load(PASSAGES) if PASSAGES.exists() else []
        cls.corpus = {}
        for name in ("final_passages.json",
                     "evaluation_v2_output/pdf_extension_passages.json"):
            path = Path(name)
            if path.exists():
                for p in json.loads(path.read_text(encoding="utf-8")):
                    cls.corpus[p["chunk_id"]] = p

    def test_packet_exists_with_35_rows(self):
        self.assertTrue(PASSAGES.exists(), "retrieval_passages_v2/ missing")
        self.assertEqual(len(self.rows), 35)

    def test_seven_applicable_questions_five_ranks_each(self):
        counts = {}
        for row in self.rows:
            counts.setdefault(row["question_id"], []).append(int(row["rank"]))
        self.assertEqual(sorted(counts), APPLICABLE)
        for q, ranks in counts.items():
            self.assertEqual(sorted(ranks), [1, 2, 3, 4, 5], q)

    def test_not_applicable_questions_absent(self):
        for row in self.rows:
            self.assertNotIn(row["question_id"], NOT_APPLICABLE)

    def test_passage_ids_and_order_match_raw_retrieved_lists(self):
        expected = {}
        for run in self.runs:
            if run["question_id"] in APPLICABLE:
                expected[run["question_id"]] = run["retrieved_passage_ids"]
        for q, retrieved in expected.items():
            # file order preserved: ranks 1..5 exactly as retrieved
            got = [r["passage_id"] for r in self.rows if r["question_id"] == q]
            self.assertEqual(got, retrieved, q)
        # identical across modes/repeats (the documented 35-row justification)
        byq = {}
        for run in self.runs:
            byq.setdefault(run["question_id"], set()).add(
                tuple(run["retrieved_passage_ids"]))
        for q in APPLICABLE:
            self.assertEqual(len(byq[q]), 1, q)

    def test_no_duplicate_passage_rows(self):
        keys = [(r["question_id"], r["passage_id"]) for r in self.rows]
        self.assertEqual(len(keys), len(set(keys)))

    def test_text_source_and_page_come_from_the_corpus(self):
        for row in self.rows:
            passage = self.corpus[row["passage_id"]]
            self.assertEqual(row["passage_text"], passage.get("chunk_text") or "",
                             row["passage_id"])
            self.assertEqual(row["source_filename"],
                             passage.get("source_filename") or "",
                             row["passage_id"])
            self.assertEqual(row["page"],
                             str(passage.get("pdf_page_number")),
                             row["passage_id"])

    def test_text_is_nonempty_for_every_row(self):
        for row in self.rows:
            self.assertTrue(row["passage_text"].strip(), row["passage_id"])


class PacketDocsTests(unittest.TestCase):
    @unittest.skipUnless(README.exists(), "README missing")
    def test_readme_covers_required_topics(self):
        text = README.read_text(encoding="utf-8")
        self.assertIn("retrieval relevance", text)
        self.assertIn("answer quality", text)
        self.assertIn("annotated_at_utc", text)
        self.assertIn("annotator_id", text)
        self.assertIn("not_applicable", text)
        self.assertIn("Q001", text)
        self.assertIn("No AI-generated judgment counts as a human annotation",
                      text)

    @unittest.skipUnless(WORKFLOW_DOC.exists(), "workflow doc missing")
    def test_workflow_doc_makes_the_v1_v2_failed_run_distinction(self):
        text = WORKFLOW_DOC.read_text(encoding="utf-8")
        self.assertIn("Version distinction", text)
        self.assertIn("completed successfully in the V2 run", text)

    @unittest.skipUnless(README.exists() and PASSAGES.exists(),
                         "packet missing")
    def test_readme_justifies_the_35_row_count(self):
        text = README.read_text(encoding="utf-8")
        self.assertIn("35", text)
        self.assertIn("one distinct top-5 list across", text)


if __name__ == "__main__":
    unittest.main()
