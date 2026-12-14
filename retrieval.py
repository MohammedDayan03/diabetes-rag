"""Deterministic cosine top-k retrieval helpers for the diabetes RAG experiment.

Relationship to the notebook
----------------------------
``ragmed.ipynb`` cell 33 defines the authoritative ``retrieve_guidelines()``:

    scores   = np.dot(embeddings, query_embedding)
    indices  = np.argsort(scores)[::-1][:top_k]

This module provides the *same ranking mathematics* with one deliberate,
documented implementation fix: **stable tie-breaking**. ``np.argsort`` on the
reversed slice is not a stable ordering for equal scores, so tied passages could
in principle be returned in different orders across runs/platforms. ``rank_topk``
uses a stable descending sort (ties resolved by original corpus index), which
leaves every non-tied ranking — i.e. all observed rankings — unchanged while
making retrieval bit-reproducible.

Rules honoured here (docs/technical_audit.md Problem 2, Phase 2):
* The query is the **raw question text only**. No patient-context fields, no
  history mode, no metadata are appended — retrieval must be identical across
  the three experimental modes.
* No reranking model, no additional retrieval component.
* Ranking uses the same normalized vectors and the same corpus order as the
  notebook.
"""

from __future__ import annotations

import numpy as np

# Documents whose primary content is not adult type-2 routine care. Used ONLY
# for audit reporting (corpus_metadata), never for filtering or ranking.
POPULATION_MISMATCH_SOURCES = frozenset({"T1DSelfCareManual.pdf"})


def rank_topk(embeddings: np.ndarray, query_vector: np.ndarray, top_k: int) -> np.ndarray:
    """Return corpus indices of the ``top_k`` most similar passages.

    ``embeddings`` must be L2-normalized rows (384-d) and ``query_vector`` a
    normalized 384-d vector, matching the notebook checkpoint artifacts.
    Ranking is the dot product (= cosine), descending, stable on ties.
    """
    if embeddings.ndim != 2:
        raise ValueError("embeddings must be a 2-D array (n_passages, dim)")
    if query_vector.shape != (embeddings.shape[1],):
        raise ValueError(
            "query_vector shape {} does not match embedding dim {}".format(
                query_vector.shape, embeddings.shape[1]
            )
        )
    if not (isinstance(top_k, int) and top_k > 0):
        raise ValueError("top_k must be a positive integer")
    scores = np.dot(embeddings, query_vector)
    # stable descending order: ties keep lower corpus index first
    order = np.argsort(-scores, kind="stable")
    return order[:top_k]


def query_construction(question: str) -> str:
    """The experiment's query text: the raw question, stripped, nothing else.

    Kept as a function so tests can assert that no patient/history content is
    ever folded into the retrieval query (identical retrieval across modes).
    """
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string")
    return question.strip()


def make_retriever(embeddings: np.ndarray, passages: list, model, top_k: int = 5):
    """Build a ``retrieve_guidelines(question, top_k=...)`` compatible callable.

    ``model`` is a sentence-transformers style encoder exposing
    ``encode([...], convert_to_numpy=True, normalize_embeddings=True)`` — the
    same encoder used to build the checkpoint artifacts.
    """
    if len(passages) != embeddings.shape[0]:
        raise ValueError(
            "passage list ({}) and embeddings ({}) are misaligned".format(
                len(passages), embeddings.shape[0]
            )
        )

    def retrieve_guidelines(question, top_k=top_k):
        query = query_construction(question)
        query_embedding = model.encode(
            [query], convert_to_numpy=True, normalize_embeddings=True
        )[0]
        indices = rank_topk(embeddings, query_embedding, top_k)
        results = []
        for rank, idx in enumerate(indices, start=1):
            p = passages[int(idx)]
            results.append({
                "rank": rank,
                "score": float(np.dot(embeddings[int(idx)], query_embedding)),
                "chunk_id": p["chunk_id"],
                "parent_chunk_id": p.get("parent_chunk_id", None),
                "document_id": p["document_id"],
                "source_filename": p["source_filename"],
                "pdf_page_number": p["pdf_page_number"],
                "chunk_text": p["chunk_text"],
            })
        return results

    return retrieve_guidelines


def audit_retrieval_results(hits: list) -> dict:
    """Report-only audit of one retrieval result (never changes ranking)."""
    mismatches = [
        {"rank": h["rank"], "source_filename": h["source_filename"]}
        for h in hits
        if h.get("source_filename") in POPULATION_MISMATCH_SOURCES
    ]
    return {
        "n_returned": len(hits),
        "top1_source": hits[0]["source_filename"] if hits else None,
        "population_mismatch_hits": mismatches,
        "usage": "report_only",
    }
