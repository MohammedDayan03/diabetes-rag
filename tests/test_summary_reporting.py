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


if __name__ == "__main__":
    unittest.main()
