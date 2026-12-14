"""Tests for retrieval.py (Phase 2).

Covers: patient-specific / guideline-specific / missing-information /
irrelevant-document / population-mismatch behaviour, query construction, and
retrieval reproducibility. Uses synthetic embeddings so no model download or
experiment run is required.
"""

import unittest

import numpy as np

from corpus_metadata import audit_from_manifest, audit_passages, label_for
from retrieval import (
    POPULATION_MISMATCH_SOURCES,
    audit_retrieval_results,
    make_retriever,
    query_construction,
    rank_topk,
)

DIM = 8


def unit(vec):
    vec = np.asarray(vec, dtype=np.float64)
    return vec / np.linalg.norm(vec)


class StubEncoder:
    """Deterministic encoder: maps known texts to fixed vectors, hashes the
    rest. Implements the sentence-transformers interface used by the runner."""

    def __init__(self, table):
        self.table = table

    def encode(self, texts, convert_to_numpy=True, normalize_embeddings=True):
        out = []
        for t in texts:
            if t in self.table:
                v = np.asarray(self.table[t], dtype=np.float64)
            else:
                # deterministic fallback from a stable hash
                seed = abs(hash(t)) % (2**32)
                rng = np.random.default_rng(seed)
                v = rng.normal(size=DIM)
            if normalize_embeddings:
                v = v / np.linalg.norm(v)
            out.append(v)
        return np.asarray(out)


# Synthetic corpus: a patient-record-like passage, a guideline passage, an
# irrelevant book passage, and a type-1 population passage.
PASSAGES = [
    {"chunk_id": "REC_1", "parent_chunk_id": None, "document_id": "record",
     "source_filename": "encounter_record.pdf", "pdf_page_number": 1,
     "chunk_text": "Recorded encounter: insulin steady, metformin no."},
    {"chunk_id": "NICE_1", "parent_chunk_id": None, "document_id": "NICE",
     "source_filename": "NICE_Guidelines.pdf", "pdf_page_number": 7,
     "chunk_text": "NICE recommends structured education at diagnosis."},
    {"chunk_id": "BOOK_1", "parent_chunk_id": None, "document_id": "book",
     "source_filename": "allchapters.pdf", "pdf_page_number": 99,
     "chunk_text": "History of diabetes mellitus in ancient Egypt."},
    {"chunk_id": "T1D_1", "parent_chunk_id": None, "document_id": "t1d",
     "source_filename": "T1DSelfCareManual.pdf", "pdf_page_number": 36,
     "chunk_text": "Type 1 diabetes: counting carbs for an insulin pump."},
]

QUERY_VECTORS = {
    "Which diabetes medication status categories are recorded?": unit(
        [1.0, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    ),
    "What does NICE recommend about structured education?": unit(
        [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    ),
    "What is NICE's position on routine finger-prick testing for adults "
    "with type 2 diabetes?": unit(
        [0.0, 0.9, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0]
    ),
    "On what calendar date did this hospital stay occur?": unit(
        [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    ),
}

EMBEDDINGS = np.vstack([
    unit([0.95, 0.05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),   # REC_1 ~ meds query
    unit([0.05, 0.95, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),   # NICE_1 ~ guideline
    unit([0.0, 0.0, 0.9, 0.1, 0.0, 0.0, 0.0, 0.0]),     # BOOK_1 ~ temporal
    unit([0.1, 0.4, 0.0, 0.0, 0.9, 0.0, 0.0, 0.0]),     # T1D_1
])

ENCODER = StubEncoder(QUERY_VECTORS)


class QueryConstructionTests(unittest.TestCase):
    def test_query_is_raw_question_stripped(self):
        q = "  Which medication is recorded?  "
        self.assertEqual(query_construction(q), "Which medication is recorded?")

    def test_query_rejects_empty_question(self):
        with self.assertRaises(ValueError):
            query_construction("   ")

    def test_query_never_contains_patient_or_mode_content(self):
        # Retrieval must be identical across modes: the query is only the
        # question text — no history fields, no mode tag.
        q = "What is NICE's position on routine finger-prick testing?"
        built = query_construction(q)
        for banned in ("no_history", "full_history", "selective_history",
                       "patient_context", "insulin", "encounter_id"):
            self.assertNotIn(banned, built)


class RankingTests(unittest.TestCase):
    def test_patient_question_ranks_record_passage_first(self):
        retriever = make_retriever(EMBEDDINGS, PASSAGES, ENCODER, top_k=5)
        hits = retriever("Which diabetes medication status categories are recorded?")
        self.assertEqual(hits[0]["chunk_id"], "REC_1")

    def test_guideline_question_ranks_guideline_first(self):
        retriever = make_retriever(EMBEDDINGS, PASSAGES, ENCODER, top_k=5)
        hits = retriever(
            "What does NICE recommend about structured education?"
        )
        self.assertEqual(hits[0]["chunk_id"], "NICE_1")

    def test_missing_information_query_still_returns_k_results(self):
        # Retrieval cannot know the answer is absent; it must return exactly
        # top_k results so the prompt can say the passages do not answer.
        retriever = make_retriever(EMBEDDINGS, PASSAGES, ENCODER, top_k=5)
        hits = retriever("On what calendar date did this hospital stay occur?")
        self.assertEqual(len(hits), len(PASSAGES))  # k capped by corpus size
        self.assertNotEqual(hits[0]["chunk_id"], "REC_1")

    def test_results_carry_source_metadata(self):
        retriever = make_retriever(EMBEDDINGS, PASSAGES, ENCODER, top_k=2)
        hits = retriever("What does NICE recommend about structured education?")
        for hit in hits:
            for key in ("rank", "score", "chunk_id", "document_id",
                        "source_filename", "pdf_page_number", "chunk_text"):
                self.assertIn(key, hit)
        self.assertEqual([h["rank"] for h in hits], [1, 2])

    def test_rank_topk_rejects_misaligned_shapes(self):
        with self.assertRaises(ValueError):
            rank_topk(EMBEDDINGS, np.ones(DIM + 1), 3)
        with self.assertRaises(ValueError):
            rank_topk(EMBEDDINGS, np.ones(DIM), 0)
        with self.assertRaises(ValueError):
            rank_topk(np.ones(DIM), np.ones(DIM), 3)

    def test_reproducibility_same_input_same_order(self):
        q = "What does NICE recommend about structured education?"
        first = [h["chunk_id"] for h in
                 make_retriever(EMBEDDINGS, PASSAGES, ENCODER, 5)(q)]
        second = [h["chunk_id"] for h in
                  make_retriever(EMBEDDINGS, PASSAGES, ENCODER, 5)(q)]
        self.assertEqual(first, second)

    def test_tied_scores_break_stably_by_corpus_index(self):
        tied = np.ones((3, DIM)) / np.sqrt(DIM)
        qv = np.ones(DIM) / np.sqrt(DIM)
        self.assertEqual(list(rank_topk(tied, qv, 3)), [0, 1, 2])
        self.assertEqual(list(rank_topk(tied, qv, 3)), list(rank_topk(tied, qv, 3)))

    def test_misaligned_passage_list_rejected(self):
        with self.assertRaises(ValueError):
            make_retriever(EMBEDDINGS, PASSAGES[:2], ENCODER, 5)


class PopulationMismatchTests(unittest.TestCase):
    def test_type1_source_is_flagged_report_only(self):
        hits = make_retriever(EMBEDDINGS, PASSAGES, ENCODER, 4)(
            "What does NICE recommend about structured education?"
        )
        audit = audit_retrieval_results(hits)
        self.assertEqual(audit["usage"], "report_only")
        self.assertIsInstance(audit["population_mismatch_hits"], list)

    def test_type1_source_labelled_and_flagged(self):
        label = label_for("T1DSelfCareManual.pdf")
        self.assertEqual(label["population"], "type1")
        self.assertTrue(label["population_mismatch_flag"])
        self.assertTrue(label["labels_provisional_filename_based"])

    def test_guideline_source_labelled(self):
        label = label_for("type-2-diabetes-in-adults-management-pdf-1837338615493.pdf")
        self.assertEqual(label["source_type"], "guideline")
        self.assertFalse(label["population_mismatch_flag"])

    def test_unknown_source_defaults_to_ambiguous_unspecified(self):
        label = label_for("mystery.pdf")
        self.assertEqual(label["source_type"], "ambiguous")
        self.assertEqual(label["population"], "unspecified")

    def test_audit_never_used_for_ranking(self):
        result = audit_passages([
            {"source_filename": "T1DSelfCareManual.pdf"},
            {"source_filename": "allchapters.pdf"},
        ])
        self.assertEqual(result["usage"], "report_only_never_used_for_ranking")
        self.assertTrue(result["verification_required"])
        self.assertEqual(len(result["type1_sources_present"]), 1)

    def test_mismatch_set_contains_type1_manual(self):
        self.assertIn("T1DSelfCareManual.pdf", POPULATION_MISMATCH_SOURCES)


class ManifestAuditTests(unittest.TestCase):
    def test_audit_from_manifest_reads_canonical_manifest(self):
        from pathlib import Path
        manifest = Path("evaluation_with_all_22_pdfs/pdf_corpus_manifest.json")
        if not manifest.exists():
            self.skipTest("canonical manifest not present")
        result = audit_from_manifest(manifest)
        self.assertEqual(result["usage"], "report_only_never_used_for_ranking")
        self.assertEqual(result["source_count"], 22)
        self.assertIn("T1DSelfCareManual.pdf", result["type1_sources_present"])


if __name__ == "__main__":
    unittest.main()
