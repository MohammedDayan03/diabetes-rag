"""Build a reproducible, evaluation-only extension from local PDF sources."""

import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np


def _file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _token_length(text, tokenizer):
    backend_tokenizer = getattr(tokenizer, "backend_tokenizer", None)
    if backend_tokenizer is not None:
        return len(
            backend_tokenizer.encode(text, add_special_tokens=True).ids
        )
    return len(tokenizer.tokenize(text)) + int(
        tokenizer.num_special_tokens_to_add(pair=False)
    )


def _token_safe_segments(text, tokenizer, max_seq_length, base_chunk_id):
    token_count = _token_length(text, tokenizer)
    if token_count <= max_seq_length:
        return [(base_chunk_id, None, text, token_count)]

    token_limit = max_seq_length - 20
    segments_text = []
    words = text.split()
    current_words = []

    def count_words(items):
        return _token_length(" ".join(items), tokenizer)

    def split_oversized_word(word):
        pending = [word]
        pieces = []
        while pending:
            piece = pending.pop(0)
            if count_words([piece]) <= token_limit:
                pieces.append(piece)
            elif len(piece) > 1:
                midpoint = len(piece) // 2
                pending[0:0] = [piece[:midpoint], piece[midpoint:]]
            else:
                raise ValueError("A single character exceeds the model token limit.")
        return pieces

    for word in words:
        if count_words([word]) > token_limit:
            if current_words:
                segments_text.append(" ".join(current_words))
                current_words = []
            segments_text.extend(split_oversized_word(word))
            continue
        candidate = current_words + [word]
        if count_words(candidate) <= token_limit:
            current_words = candidate
            continue
        if current_words:
            segments_text.append(" ".join(current_words))
        overlap = current_words[-10:]
        while overlap and count_words(overlap + [word]) > token_limit:
            overlap = overlap[1:]
        current_words = overlap + [word]
    if current_words:
        segments_text.append(" ".join(current_words))

    segments = []
    for part_number, segment_text in enumerate(segments_text, start=1):
        count = _token_length(segment_text, tokenizer)
        if count > max_seq_length:
            raise ValueError("Token-safe segmentation exceeded the model limit.")
        segments.append((
            "{}_sub{}".format(base_chunk_id, part_number),
            base_chunk_id,
            segment_text,
            count,
        ))
    return segments


def build_pdf_corpus(
    *,
    pdf_paths,
    existing_passages,
    existing_embeddings,
    embedding_model,
    tokenizer,
    max_seq_length,
    clean_passage_text,
    meaningful_word_count,
    output_dir,
):
    """Extract, chunk, clean, and embed PDFs without changing Stage 1 artifacts."""
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    from pypdf import PdfReader

    started = time.perf_counter()
    paths = sorted((Path(path).resolve() for path in pdf_paths), key=lambda p: p.name.casefold())
    if not paths:
        raise ValueError("No project PDF files were provided.")
    if len({path.name.casefold() for path in paths}) != len(paths):
        raise ValueError("PDF basenames must be unique for source attribution.")
    if max_seq_length <= 20:
        raise ValueError("The embedding model token limit is too small.")

    base_vectors = np.asarray(existing_embeddings)
    if (
        base_vectors.ndim != 2
        or base_vectors.shape[0] != len(existing_passages)
        or not np.isfinite(base_vectors).all()
    ):
        raise ValueError("Existing passage and embedding artifacts are not aligned.")

    existing_sources = {
        str(passage.get("source_filename", "")).casefold()
        for passage in existing_passages
    }
    known_texts = {
        str(passage.get("cleaned_chunk_text") or passage.get("chunk_text") or "")
        .strip()
        .casefold()
        for passage in existing_passages
    }
    known_texts.discard("")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1800,
        chunk_overlap=250,
        length_function=len,
    )
    uncertain_patterns = {
        "evidence_review",
        "practice_effect",
        "repeated_fragment",
    }
    footer_only_patterns = {
        "nice_copyright_footer",
        "nice_notice_of_rights",
        "page_footer",
        "who_copyright_or_license",
    }
    supplemental = []
    sources = []

    for path in paths:
        source_name = path.name
        source_hash = _file_sha256(path)
        source_record = {
            "source_filename": source_name,
            "sha256": source_hash,
            "size_bytes": path.stat().st_size,
            "reused_from_existing_index": source_name.casefold() in existing_sources,
            "page_count": None,
            "extractable_pages": None,
            "empty_pages": None,
            "page_extraction_errors": [],
            "raw_chunk_count": 0,
            "indexed_passage_count": 0,
            "duplicate_passage_count": 0,
            "excluded_passage_count": 0,
            "status": "pending",
        }
        if source_record["reused_from_existing_index"]:
            source_record["indexed_passage_count"] = sum(
                str(passage.get("source_filename", "")).casefold()
                == source_name.casefold()
                for passage in existing_passages
            )
            source_record["status"] = "reused_existing_passages"
            sources.append(source_record)
            continue

        try:
            reader = PdfReader(str(path), strict=False)
            source_record["page_count"] = len(reader.pages)
            source_record["extractable_pages"] = 0
            source_record["empty_pages"] = []
        except Exception as exc:
            source_record["status"] = "pdf_open_failed"
            source_record["page_extraction_errors"].append({
                "page": None,
                "error_kind": type(exc).__name__,
            })
            sources.append(source_record)
            continue

        doc_id = "PDF_{}_{}".format(
            re.sub(r"[^A-Za-z0-9]+", "_", path.stem).strip("_")[:48],
            source_hash[:10],
        )
        for page_number, page in enumerate(reader.pages, start=1):
            try:
                extracted_text = (page.extract_text() or "").strip()
            except Exception as exc:
                source_record["page_extraction_errors"].append({
                    "page": page_number,
                    "error_kind": type(exc).__name__,
                })
                continue
            if not extracted_text:
                source_record["empty_pages"].append(page_number)
                continue

            source_record["extractable_pages"] += 1
            normalized_text = " ".join(extracted_text.split())
            for chunk_number, chunk_text in enumerate(
                splitter.split_text(normalized_text),
                start=1,
            ):
                source_record["raw_chunk_count"] += 1
                base_chunk_id = "{}_P{}_C{}".format(
                    doc_id, page_number, chunk_number
                )
                segments = _token_safe_segments(
                    chunk_text, tokenizer, max_seq_length, base_chunk_id
                )
                for chunk_id, parent_chunk_id, segment_text, _ in segments:
                    cleaned_text, detected_patterns = clean_passage_text(segment_text)
                    word_count = meaningful_word_count(cleaned_text)
                    footer_only = (
                        bool(detected_patterns)
                        and word_count < 20
                        and set(detected_patterns).issubset(footer_only_patterns)
                    )
                    if footer_only or word_count < 20:
                        source_record["excluded_passage_count"] += 1
                        continue
                    cleaned_token_count = _token_length(cleaned_text, tokenizer)
                    if cleaned_token_count > max_seq_length:
                        raise ValueError(
                            "A cleaned passage exceeds the embedding model token limit: "
                            + chunk_id
                        )

                    if any(
                        pattern in detected_patterns
                        for pattern in uncertain_patterns
                    ):
                        cleaning_status = "uncertain_review"
                        cleaning_reason = (
                            "Potentially repeated or non-clinical explanatory text "
                            "was retained pending review."
                        )
                    elif cleaned_text != normalized_text and cleaned_text != segment_text:
                        cleaning_status = "footer_removed"
                        cleaning_reason = (
                            "Approved footer or copyright text was removed; "
                            "the passage content was preserved."
                        )
                    else:
                        cleaning_status = "unchanged"
                        cleaning_reason = (
                            "No approved footer removal pattern was detected."
                        )

                    normalized_cleaned = cleaned_text.strip().casefold()
                    if normalized_cleaned in known_texts:
                        source_record["duplicate_passage_count"] += 1
                        continue
                    known_texts.add(normalized_cleaned)
                    passage = {
                        "chunk_id": chunk_id,
                        "parent_chunk_id": parent_chunk_id,
                        "document_id": doc_id,
                        "source_filename": source_name,
                        "pdf_page_number": page_number,
                        "chunk_text": cleaned_text,
                        "original_chunk_text": segment_text,
                        "cleaned_chunk_text": cleaned_text,
                        "token_count": cleaned_token_count,
                        "cleaning_status": cleaning_status,
                        "cleaning_patterns": list(detected_patterns),
                        "cleaning_reason": cleaning_reason,
                        "meaningful_word_count_after_cleaning": word_count,
                    }
                    supplemental.append(passage)
                    source_record["indexed_passage_count"] += 1

        if source_record["indexed_passage_count"]:
            source_record["status"] = (
                "indexed_with_page_extraction_errors"
                if source_record["page_extraction_errors"]
                else "indexed"
            )
        elif source_record["extractable_pages"] == 0:
            source_record["status"] = "no_extractable_text"
        else:
            source_record["status"] = "no_eligible_passages"
        sources.append(source_record)

    passage_texts = [
        passage["cleaned_chunk_text"] for passage in supplemental
    ]
    max_passage_token_count = max(
        (_token_length(text, tokenizer) for text in passage_texts),
        default=0,
    )
    if max_passage_token_count > max_seq_length:
        raise ValueError(
            "A supplemental passage exceeds the embedding model token limit."
        )
    if passage_texts:
        supplemental_vectors = embedding_model.encode(
            passage_texts,
            batch_size=32,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=True,
        )
        supplemental_vectors = np.asarray(supplemental_vectors)
        if (
            supplemental_vectors.ndim != 2
            or supplemental_vectors.shape[0] != len(supplemental)
            or supplemental_vectors.shape[1] != base_vectors.shape[1]
            or not np.isfinite(supplemental_vectors).all()
        ):
            raise ValueError("Supplemental embeddings failed alignment validation.")
        norms = np.linalg.norm(supplemental_vectors, axis=1)
        if not np.allclose(norms, 1.0, atol=1e-4):
            raise ValueError("Supplemental embeddings are not normalized.")
        combined_embeddings = np.vstack((base_vectors, supplemental_vectors))
    else:
        supplemental_vectors = np.empty((0, base_vectors.shape[1]), dtype=base_vectors.dtype)
        combined_embeddings = base_vectors.copy()
    combined_passages = list(existing_passages) + supplemental
    if combined_embeddings.shape[0] != len(combined_passages):
        raise ValueError("Combined passage and embedding counts do not match.")

    manifest = {
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source_count": len(paths),
        "existing_sources_reused": sum(
            source["reused_from_existing_index"] for source in sources
        ),
        "new_sources_processed": sum(
            not source["reused_from_existing_index"] for source in sources
        ),
        "base_passage_count": len(existing_passages),
        "supplemental_passage_count": len(supplemental),
        "combined_passage_count": len(combined_passages),
        "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
        "embedding_dimensions": int(combined_embeddings.shape[1]),
        "max_supplemental_passage_tokens": max_passage_token_count,
        "chunk_size_characters": 1800,
        "chunk_overlap_characters": 250,
        "max_embedding_tokens": int(max_seq_length),
        "exact_cleaned_text_duplicates_removed": sum(
            source["duplicate_passage_count"] for source in sources
        ),
        "preparation_seconds": round(time.perf_counter() - started, 3),
        "limitations": [
            "PDF text was extracted with pypdf; image-only pages were not OCRed.",
            "Empty pages and page-level extraction errors are recorded per source.",
            "The merged allchapters PDF may overlap content in separately supplied PDFs.",
            "New PDF-derived passages are evaluation-only; Stage 1 files are unchanged.",
        ],
        "sources": sources,
    }

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "pdf_extension_passages.json").write_text(
        json.dumps(supplemental, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (output_dir / "pdf_corpus_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    np.save(output_dir / "pdf_extension_embeddings.npy", supplemental_vectors)
    return combined_passages, combined_embeddings, manifest
