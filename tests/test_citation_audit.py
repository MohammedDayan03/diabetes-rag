"""Tests for citation_audit.py (Phase 5 / Problem 4).

Verifies the four separated levels and the hard rule that no code path ever
reports a citation as evidence-grounded without human verification.
"""

import unittest

from citation_audit import (
    APPROPRIATENESS_MIN_TOKENS,
    SUPPORT_MIN_TOKENS,
    audit_run,
    check_appropriateness,
    check_identifier_validity,
    check_presence,
    check_support,
    write_report,
)

SOURCES = [
    {
        "citation": "[S1]",
        "passage_id": "NICE_P7_C1",
        "chunk_text": ("NICE recommends structured education for adults "
                       "with type 2 diabetes at diagnosis."),
    },
    {
        "citation": "[S2]",
        "passage_id": "BOOK_P99_C1",
        "chunk_text": "History of diabetes mellitus in ancient Egypt.",
    },
]

ANSWER_SUPPORTING = (
    "NICE recommends structured education for adults with type 2 diabetes "
    "at diagnosis. [S1] The guidelines also mention ancient origins. [S2]"
)
ANSWER_UNSUPPORTED = (
    "The encounter diagnosis codes are Amputee, Blind, CAD. [S1]"
)


class Level1IdentifierTests(unittest.TestCase):
    def test_known_labels_are_valid(self):
        result = check_identifier_validity("[S1] and [S2]", ["[S1]", "[S2]"])
        self.assertTrue(result["valid"])
        self.assertEqual(result["unknown_labels"], [])

    def test_unknown_label_is_invalid(self):
        result = check_identifier_validity("Claim [S9]", ["[S1]"])
        self.assertFalse(result["valid"])
        self.assertEqual(result["unknown_labels"], ["S9"])

    def test_level1_is_deterministic_not_heuristic(self):
        result = check_identifier_validity("[S1]", ["[S1]"])
        self.assertEqual(result["judgment_origin"], "deterministic_code")
        self.assertFalse(result["human_verification_required"])


class Level2PresenceTests(unittest.TestCase):
    def test_citation_present_and_all_labels_used(self):
        result = check_presence("[S1] x [S2]", ["[S1]", "[S2]"])
        self.assertTrue(result["cites_any"])
        self.assertTrue(result["all_supplied_labels_used"])

    def test_partial_usage_reported(self):
        result = check_presence("[S1]", ["[S1]", "[S2]"])
        self.assertTrue(result["cites_any"])
        self.assertFalse(result["all_supplied_labels_used"])
        self.assertEqual(result["uncited_supplied_labels"], ["[S2]"])

    def test_no_citations(self):
        result = check_presence("No citation here.", ["[S1]"])
        self.assertFalse(result["cites_any"])


class Level3SupportTests(unittest.TestCase):
    def test_supporting_passage_passes_heuristic(self):
        result = check_support(
            ANSWER_SUPPORTING, "[S1]", SOURCES[0]["chunk_text"]
        )
        self.assertTrue(result["heuristic_pass"])
        self.assertGreaterEqual(result["overlap_tokens"], SUPPORT_MIN_TOKENS)

    def test_unsupporting_passage_fails_heuristic(self):
        # Identifier valid, but the passage (NICE education text) does not
        # contain the claim's content (diagnosis codes).
        result = check_support(
            ANSWER_UNSUPPORTED, "[S1]", SOURCES[0]["chunk_text"]
        )
        self.assertFalse(result["heuristic_pass"])

    def test_support_is_always_labelled_ai_assisted(self):
        result = check_support(
            ANSWER_SUPPORTING, "[S1]", SOURCES[0]["chunk_text"]
        )
        self.assertEqual(
            result["judgment_origin"], "ai_assisted_lexical_heuristic"
        )
        self.assertTrue(result["human_verification_required"])
        self.assertIsNone(result["human_verified"])

    def test_support_never_auto_verifies(self):
        for answer, passage in (
            (ANSWER_SUPPORTING, SOURCES[0]["chunk_text"]),
            (ANSWER_UNSUPPORTED, SOURCES[1]["chunk_text"]),
        ):
            result = check_support(answer, "[S1]", passage)
            self.assertIsNone(result["human_verified"])


class Level4AppropriatenessTests(unittest.TestCase):
    def test_question_passage_overlap_recorded(self):
        result = check_appropriateness(
            "What does NICE recommend about structured education?",
            SOURCES[0]["chunk_text"],
        )
        self.assertEqual(result["level"], 4)
        self.assertGreaterEqual(result["overlap_tokens"], 1)
        self.assertTrue(result["human_verification_required"])
        self.assertIsNone(result["human_verified"])

    def test_irrelevant_passage_scores_low_overlap(self):
        result = check_appropriateness(
            "What does NICE recommend about structured education?",
            "Ancient Egypt papyrus remedies for scorpion bites.",
        )
        self.assertLess(result["overlap_tokens"], APPROPRIATENESS_MIN_TOKENS)
        self.assertFalse(result["heuristic_pass"])


class AuditRunTests(unittest.TestCase):
    def test_evidence_grounded_is_never_set_by_code(self):
        audit = audit_run("question", ANSWER_SUPPORTING, SOURCES)
        self.assertIsNone(audit["summary"]["evidence_grounded"])
        self.assertEqual(
            audit["summary"]["grounding_status"],
            "not_established_pending_human_verification",
        )

    def test_identifier_valid_but_unsupported_is_reportable(self):
        # Problem 4: valid identifier, no grounding claim.
        audit = audit_run("Which codes are recorded?", ANSWER_UNSUPPORTED, SOURCES)
        self.assertTrue(audit["summary"]["identifier_valid"])
        self.assertIsNone(audit["summary"]["evidence_grounded"])
        support = audit["levels"]["3_support"]
        self.assertFalse(support["all_labels_heuristic_pass"])

    def test_per_label_rows_carry_passage_ids(self):
        audit = audit_run("question", ANSWER_SUPPORTING, SOURCES)
        labels = {r["label"] for r in audit["levels"]["3_support"]["per_label"]}
        self.assertEqual(labels, {"[S1]", "[S2]"})

    def test_empty_answer_produces_empty_citations(self):
        audit = audit_run("question", "", SOURCES)
        self.assertEqual(audit["summary"]["n_cited_labels"], 0)
        self.assertFalse(audit["summary"]["cites_any"])

    def test_uncited_supplied_labels_not_in_level3(self):
        audit = audit_run("question", "No citations at all.", SOURCES)
        self.assertEqual(audit["levels"]["3_support"]["per_label"], [])
        self.assertIsNone(
            audit["levels"]["3_support"]["all_labels_heuristic_pass"]
        )


class ReportWriterTests(unittest.TestCase):
    def test_report_contains_human_verified_blank_and_status(self):
        import tempfile
        from pathlib import Path

        audit = audit_run("q1", ANSWER_SUPPORTING, SOURCES)
        rows = [{"run_id": "r1", "question_id": "q1", "audit": audit}]
        with tempfile.TemporaryDirectory() as tmp:
            path = write_report(rows, Path(tmp) / "citation_audit.csv")
            import csv
            with path.open(encoding="utf-8", newline="") as fh:
                written = list(csv.DictReader(fh))
            self.assertTrue(written)
            for row in written:
                self.assertEqual(row["human_verified"], "")
                self.assertEqual(row["evidence_grounded"], "")
                self.assertEqual(
                    row["grounding_status"],
                    "not_established_pending_human_verification",
                )
            # level-1 rows present alongside level-3 rows
            self.assertTrue(any(row["level"] == "1" for row in written))
            self.assertTrue(any(row["level"] == "3" for row in written))


if __name__ == "__main__":
    unittest.main()
