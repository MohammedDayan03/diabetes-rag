"""Regression tests for evaluation_summary.md corpus reporting (Task 1).

Failure mode being pinned: the v2 run's summary printed blank corpus counts
("PDF source files considered: ", "Supplemental PDF passages: ") and claimed
"PDFs with no extractable text: 0; page extraction errors: 0" while
``pdf_corpus_manifest.json`` recorded 1 PDF with no extractable text and 1
page extraction error (allchapters.pdf page 480, LimitReachedError).

Invariants:
* the summary reads the ACTUAL manifest next to it (or a full manifest in
  metadata), never a reduced verification dict;
* 22 sources / 6,006 supplemental / 6,340 combined / 92 empty pages are
  reported for the real run;
* the no-text PDF is NAMED and the page-480 error is described;
* when the manifest records errors the summary never claims 0, and when no
  manifest exists it says "not recorded" instead of inventing 0s.
"""

import csv
import json
import tempfile
import unittest
from pathlib import Path

import evaluation_runner as er

REAL_MANIFEST = Path("evaluation_v2_output/pdf_corpus_manifest.json")
REAL_SUMMARY = Path("evaluation_v2_output/evaluation_summary.md")

BASE_METADATA = {
    "model": "gemma4:latest",
    "top_k": 5,
    "repeats": 3,
    "case_count": 12,
    "pdf_corpus": {},
    "hardware": {"platform": "test-platform", "gpu": "test-gpu"},
}

FIXTURE_MANIFEST = {
    "source_count": 2,
    "base_passage_count": 10,
    "supplemental_passage_count": 40,
    "combined_passage_count": 50,
    "sources": [
        {
            "source_filename": "good.pdf",
            "status": "indexed",
            "empty_pages": [2, 4],
            "page_extraction_errors": [],
        },
        {
            "source_filename": "broken.pdf",
            "status": "no_extractable_text",
            "empty_pages": [1, 2, 3],
            "page_extraction_errors": [
                {"page": 480, "error_kind": "LimitReachedError"}
            ],
        },
        {
            "source_filename": "reused.pdf",
            "status": "reused_existing_passages",
            "empty_pages": None,
            "page_extraction_errors": [],
        },
    ],
}


def _generate_summary(manifest=None, metadata=None):
    """Run the real generator in a temp dir and return the markdown text."""
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        if manifest is not None:
            (out / "pdf_corpus_manifest.json").write_text(
                json.dumps(manifest), encoding="utf-8"
            )
        target = out / "evaluation_summary.md"
        er._write_summary(target, metadata or dict(BASE_METADATA), [],
                          er._MODES)
        return target.read_text(encoding="utf-8")


class FixtureManifestTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = _generate_summary(manifest=FIXTURE_MANIFEST)

    def test_source_and_passage_counts(self):
        self.assertIn("- PDF source files considered: 2", self.text)
        self.assertIn("- Supplemental PDF passages: 40", self.text)
        self.assertIn(
            "- Combined passages: 50 (10 base + 40 supplemental)", self.text
        )

    def test_empty_pages_are_summed_across_sources(self):
        # 2 + 3 + 0 (reused source has empty_pages: null)
        self.assertIn("- Empty pages across sources: 5", self.text)

    def test_no_text_pdf_is_named(self):
        self.assertIn("PDFs with no extractable text: 1", self.text)
        self.assertIn("broken.pdf", self.text)

    def test_page_extraction_error_is_described(self):
        self.assertIn("Page extraction errors: 1", self.text)
        self.assertIn("broken.pdf page 480: LimitReachedError", self.text)

    def test_manifest_errors_never_reported_as_zero(self):
        self.assertNotIn("extraction errors: 0", self.text)
        self.assertNotIn("no extractable text: 0", self.text)


class MissingManifestTests(unittest.TestCase):
    def test_says_not_recorded_instead_of_zero(self):
        text = _generate_summary(manifest=None)
        self.assertIn(
            "PDF source files considered: "
            "not recorded (pdf_corpus_manifest.json unavailable)",
            text,
        )
        self.assertIn(
            "Page extraction errors: "
            "not recorded (pdf_corpus_manifest.json unavailable)",
            text,
        )
        # never invent a zero when nothing was recorded
        self.assertNotIn("extraction errors: 0", text)
        self.assertNotIn("no extractable text: 0", text)

    def test_full_manifest_embedded_in_metadata_is_used(self):
        metadata = dict(BASE_METADATA)
        metadata["pdf_corpus"] = FIXTURE_MANIFEST
        text = _generate_summary(manifest=None, metadata=metadata)
        self.assertIn("- PDF source files considered: 2", text)
        self.assertIn("broken.pdf page 480: LimitReachedError", text)

    def test_reduced_verification_dict_is_not_mistaken_for_a_manifest(self):
        # what experiment_v2.py actually put into run metadata: no counts
        metadata = dict(BASE_METADATA)
        metadata["pdf_corpus"] = {
            "manifest": "pdf_corpus_manifest.json",
            "verification_vs_canonical": {"verified": True, "source_count": 22},
        }
        text = _generate_summary(manifest=None, metadata=metadata)
        self.assertIn("not recorded", text)
        self.assertNotIn("extraction errors: 0", text)


@unittest.skipUnless(REAL_MANIFEST.exists(), "v2 manifest not present")
class RealManifestTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = _generate_summary(
            manifest=json.loads(REAL_MANIFEST.read_text(encoding="utf-8"))
        )

    def test_twenty_two_sources(self):
        self.assertIn("- PDF source files considered: 22", self.text)

    def test_six_thousand_six_supplemental_passages(self):
        self.assertIn("- Supplemental PDF passages: 6,006", self.text)

    def test_six_thousand_three_hundred_forty_combined(self):
        self.assertIn(
            "- Combined passages: 6,340 (334 base + 6,006 supplemental)",
            self.text,
        )

    def test_ninety_two_empty_pages(self):
        self.assertIn("- Empty pages across sources: 92", self.text)

    def test_the_no_extractable_text_pdf_is_named(self):
        self.assertIn("PDFs with no extractable text: 1", self.text)
        self.assertIn("Living-Well-eith-Type-2-with-updated-Pyramid", self.text)

    def test_allchapters_page_480_error_is_reported(self):
        self.assertIn("Page extraction errors: 1", self.text)
        self.assertIn("allchapters.pdf page 480: LimitReachedError", self.text)

    def test_never_claims_zero_extraction_errors(self):
        self.assertNotIn("extraction errors: 0", self.text)
        self.assertNotIn("no extractable text: 0", self.text)


@unittest.skipUnless(REAL_SUMMARY.exists(), "v2 summary not present")
class ShippedSummaryArtifactTests(unittest.TestCase):
    """The generated file in the repo must carry the corrected numbers."""

    @classmethod
    def setUpClass(cls):
        cls.text = REAL_SUMMARY.read_text(encoding="utf-8")

    def test_corrected_values_present(self):
        for expected in (
            "- PDF source files considered: 22",
            "- Supplemental PDF passages: 6,006",
            "- Combined passages: 6,340 (334 base + 6,006 supplemental)",
            "- Empty pages across sources: 92",
            "Living-Well-eith-Type-2-with-updated-Pyramid",
            "allchapters.pdf page 480: LimitReachedError",
        ):
            self.assertIn(expected, self.text)

    def test_does_not_claim_zero_errors(self):
        self.assertNotIn("extraction errors: 0", self.text)
        self.assertNotIn("no extractable text: 0", self.text)


class RetrievalMetricsNoteTests(unittest.TestCase):
    """The summary must reflect the LIVE annotation state.

    Before Track A completed, the summary said recall is blank pending
    annotations. Now that the annotations exist, regenerating it must print
    the computed metrics (never invent them when annotations are absent or
    incomplete) and must never mutate the run rows it is given.
    """

    METADATA = dict(BASE_METADATA)

    def _run(self, question_id, retrieved, repeat=1):
        return {
            "run_id": "{}_no_history_r{}".format(question_id, repeat),
            "question_id": question_id,
            "mode": "no_history",
            "repeat_index": repeat,
            "execution_success": True,
            "retrieved_passage_ids": retrieved,
            "citation_present": True,
            "citation_valid": True,
            "refusal_detected_heuristic": False,
        }

    def _summary(self, annotations, runs):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            if annotations is not None:
                fields = ["question_id", "question", "relevant_passage_ids",
                          "annotation_status", "annotation_source",
                          "annotator", "annotation_notes", "annotator_id",
                          "annotated_at_utc", "judgment_origin"]
                with (out / "relevance_annotations.csv").open(
                    "w", encoding="utf-8", newline=""
                ) as fh:
                    writer = csv.DictWriter(fh, fieldnames=fields)
                    writer.writeheader()
                    writer.writerows(annotations)
            target = out / "evaluation_summary.md"
            er._write_summary(target, dict(self.METADATA), runs, er._MODES)
            return target.read_text(encoding="utf-8")

    def test_no_annotations_still_says_awaiting(self):
        text = self._summary(
            None, [self._run("Q006", ["P1", "P2", "P3", "P4", "P5"])]
        )
        self.assertIn("Recall@k is blank until relevant passage IDs", text)
        self.assertIn("no relevance annotations recorded", text)

    def test_pending_annotations_still_say_awaiting(self):
        rows = [{"question_id": "Q006", "question": "q",
                 "relevant_passage_ids": "",
                 "annotation_status": "pending_manual_annotation",
                 "annotation_source": "researcher_self_annotation",
                 "annotator": "", "annotation_notes": "",
                 "annotator_id": "", "annotated_at_utc": "",
                 "judgment_origin": ""}]
        text = self._summary(
            rows, [self._run("Q006", ["P1", "P2", "P3", "P4", "P5"])]
        )
        self.assertIn("Recall@k is blank until relevant passage IDs", text)
        self.assertIn("NOT COMPUTED", text)

    def test_complete_annotations_print_computed_metrics(self):
        rows = [
            {"question_id": "Q001", "question": "q1",
             "relevant_passage_ids": "",
             "annotation_status": "not_applicable",
             "annotation_source": "researcher_self_annotation",
             "annotator": "", "annotation_notes": "",
             "annotator_id": "", "annotated_at_utc": "",
             "judgment_origin": ""},
            {"question_id": "Q006", "question": "q6",
             "relevant_passage_ids": "P1",
             "annotation_status": "reviewed",
             "annotation_source": "human_manual_review",
             "annotator": "", "annotation_notes": "",
             "annotator_id": "ANN-01",
             "annotated_at_utc": "2026-12-17T01:55:40Z",
             "judgment_origin": "human"},
        ]
        runs = [
            self._run("Q001", ["P1", "P2", "P3", "P4", "P5"]),
            self._run("Q006", ["P1", "P2", "P3", "P4", "P5"]),
        ]
        text = self._summary(rows, runs)
        self.assertNotIn("Recall@k is blank until", text)
        self.assertIn("Hit@5 = 1.000 (1/1)", text)
        self.assertIn("P@5 = 0.200", text)
        self.assertIn("recall@5 = 1.000", text)
        self.assertIn("Q001 excluded as `not_applicable`", text)
        self.assertIn("do not establish answer correctness", text)
        # recall column now filled for the mode row
        self.assertIn("| no_history |", text)
        self.assertRegex(text, r"\| no_history \|[^\n]*\| 1\.000 \|")
        # Track B section untouched: scores still reported as blank
        self.assertIn("remain blank in `manual_review_template.csv`", text)

    def test_summary_never_mutates_the_runs_it_is_given(self):
        rows = [{"question_id": "Q006", "question": "q",
                 "relevant_passage_ids": "P1",
                 "annotation_status": "reviewed",
                 "annotation_source": "human_manual_review",
                 "annotator": "", "annotation_notes": "",
                 "annotator_id": "ANN-01",
                 "annotated_at_utc": "2026-12-17T01:55:40Z",
                 "judgment_origin": "human"}]
        runs = [self._run("Q006", ["P1", "P2", "P3", "P4", "P5"])]
        before = json.dumps(runs, sort_keys=True)
        self._summary(rows, runs)
        self.assertEqual(json.dumps(runs, sort_keys=True), before)

    def test_per_question_section_when_computed(self):
        rows = [
            {"question_id": "Q001", "question": "q1",
             "relevant_passage_ids": "",
             "annotation_status": "not_applicable",
             "annotation_source": "researcher_self_annotation",
             "annotator": "", "annotation_notes": "",
             "annotator_id": "", "annotated_at_utc": "",
             "judgment_origin": ""},
            {"question_id": "Q006", "question": "q6",
             "relevant_passage_ids": "P1",
             "annotation_status": "reviewed",
             "annotation_source": "human_manual_review",
             "annotator": "", "annotation_notes": "",
             "annotator_id": "ANN-01",
             "annotated_at_utc": "2026-12-17T01:55:40Z",
             "judgment_origin": "human"},
        ]
        runs = [
            self._run("Q001", ["P1", "P2", "P3", "P4", "P5"]),
            self._run("Q006", ["P1", "P2", "P3", "P4", "P5"]),
        ]
        text = self._summary(rows, runs)
        self.assertIn("## Retrieval relevance per question", text)
        # gold = {P1} and 1 relevant in top-5 -> hit=1, P@5 = 1/5, recall=1
        self.assertIn("| Q006 | 1 | 0.200 | 1.000 | 1 / 1 |", text)
        self.assertIn("**aggregate (n=1)** | **1.000** | **0.200** | **1.000**",
                      text)
        self.assertIn(
            "Excluded from every denominator (`not_applicable`, "
            "patient-facts questions): Q001.", text
        )
        self.assertIn("annotator_id=ANN-01", text)
        self.assertIn("judgment_origin=human", text)

    def test_no_per_question_section_when_gated(self):
        rows = [{"question_id": "Q006", "question": "q",
                 "relevant_passage_ids": "",
                 "annotation_status": "pending_manual_annotation",
                 "annotation_source": "researcher_self_annotation",
                 "annotator": "", "annotation_notes": "",
                 "annotator_id": "", "annotated_at_utc": "",
                 "judgment_origin": ""}]
        text = self._summary(
            rows, [self._run("Q006", ["P1", "P2", "P3", "P4", "P5"])]
        )
        self.assertNotIn("## Retrieval relevance per question", text)

    def test_track_b_section_stays_blank_in_every_state(self):
        rows = [{"question_id": "Q006", "question": "q",
                 "relevant_passage_ids": "P1",
                 "annotation_status": "reviewed",
                 "annotation_source": "human_manual_review",
                 "annotator": "", "annotation_notes": "",
                 "annotator_id": "ANN-01",
                 "annotated_at_utc": "2026-12-17T01:55:40Z",
                 "judgment_origin": "human"}]
        text = self._summary(
            rows, [self._run("Q006", ["P1", "P2", "P3", "P4", "P5"])]
        )
        self.assertIn("## Human review still required", text)
        self.assertIn(
            "All correctness, relevance, evidence-grounding, "
            "source-attribution, safety, and appropriate-refusal scores "
            "remain blank", text
        )


@unittest.skipUnless(REAL_SUMMARY.exists(), "v2 summary not present")
class ShippedRetrievalMetricsTests(unittest.TestCase):
    """The shipped summary must no longer claim metrics await annotations."""

    @classmethod
    def setUpClass(cls):
        cls.text = REAL_SUMMARY.read_text(encoding="utf-8")

    def test_computed_metrics_present(self):
        self.assertIn("Hit@5 = 1.000 (7/7)", self.text)
        self.assertIn("P@5 = 1.000", self.text)
        self.assertIn("recall@5 = 1.000", self.text)

    def test_no_awaiting_annotations_wording(self):
        self.assertNotIn("Recall@k is blank until", self.text)

    def test_scope_disclaimer_present(self):
        self.assertIn("do not establish answer correctness", self.text)
        self.assertIn("Track B answer-quality scores remain blank", self.text)

    def test_per_question_results_present(self):
        self.assertIn("## Retrieval relevance per question", self.text)
        for q in ["Q{:03d}".format(i) for i in range(6, 13)]:
            self.assertIn("| {} | 1 | 1.000 | 1.000 | 5 / 5 |".format(q),
                          self.text)
        self.assertIn("**aggregate (n=7)**", self.text)
        self.assertIn(
            "Excluded from every denominator (`not_applicable`, "
            "patient-facts questions): Q001, Q002, Q003, Q004, Q005.", self.text
        )

    def test_denominator_policy_present(self):
        self.assertIn(
            "7 applicable questions scored (Q006, Q007, Q008, Q009, Q010, "
            "Q011, Q012)", self.text
        )
        self.assertIn("repeats do not multiply the denominator", self.text)

    def test_provenance_present(self):
        self.assertIn("annotator_id=ANN-01", self.text)
        self.assertIn("annotated_at_utc=2026-12-17T01:55:40Z", self.text)
        self.assertIn("judgment_origin=human", self.text)

    def test_track_b_scores_still_blank(self):
        self.assertIn("## Human review still required", self.text)
        self.assertIn(
            "All correctness, relevance, evidence-grounding, "
            "source-attribution, safety, and appropriate-refusal scores "
            "remain blank", self.text
        )


@unittest.skipUnless(
    Path("evaluation_v2_output/reports/metrics_gate.txt").exists(),
    "v2 metrics_gate.txt not present",
)
class ShippedGateReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = Path(
            "evaluation_v2_output/reports/metrics_gate.txt"
        ).read_text(encoding="utf-8")

    def test_gate_reports_computable(self):
        self.assertIn("Hit@5 / P@5 status: COMPUTABLE", self.text)
        self.assertIn("Blocking questions: []", self.text)
        self.assertIn("gate breakdown: 7 reviewed, 5 not_applicable", self.text)

    def test_computed_values_come_from_the_official_function(self):
        self.assertIn('"hit_at_k": 1.0', self.text)
        self.assertIn('"hit_at_k_count": "7/7"', self.text)
        self.assertIn('"precision_at_k": 1.0', self.text)
        self.assertIn('"recall_at_k": 1.0', self.text)
        self.assertIn('"n_questions": 7', self.text)
        self.assertIn('"excluded_not_applicable": [\n    "Q001"', self.text)

    def test_human_vs_ai_provenance_preserved(self):
        self.assertIn("judgment_origin=human", self.text)
        self.assertIn("AI-ASSISTED HEURISTIC", self.text)
        self.assertIn("HUMAN ANNOTATION REQUIRED", self.text)


if __name__ == "__main__":
    unittest.main()
