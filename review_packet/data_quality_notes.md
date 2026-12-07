# Data quality notes

Derived from saved evaluation outputs only. Original evaluation files were not edited; new files are in `review_packet/`.
The encounter is labeled `EVAL-1`. Raw encounter and patient identifiers are omitted. Run, question, and passage IDs remain because the requested schemas require them.

## Run integrity and CSV/JSON consistency

- JSON run records: 108; source CSV data rows: 108.
- Duplicate run IDs in JSON: 0; duplicate run IDs in source CSV: 0.
- Run IDs missing or extra in manual-review template: 0.
- Mismatches across 43 columns shared by source JSON and CSV: 0.
- All runs joined to the manual-review template; source JSON/CSV shared fields matched.
- Two recorded generation failures: selective-history Q010 and Q012, repeat 1.

## Missing values and review status

- Null answer: 2; null `total_prompt_tokens`: 2. Both correspond to failed generation calls; their prompt preflight token counts are separate fields.
- Null `patient_context_tokens`: 0; `generation_seconds`: 0; `total_seconds`: 0.
- Null `citation_present`: 2; `citation_valid`: 80 (no citation-bearing answer or failed call); refusal-detector result: 2 (failed calls).
- Null recall@k: 108 runs. Relevance annotation statuses: {"not_applicable": 5, "pending_manual_annotation": 7}. Nonblank relevant-passage-ID annotations: 0.
- All manual-review scores, appropriateness fields, reviewer/notes, and packet `relevant_passage_ids` remain blank.

## Retrieval and passage joins

- Retrieval-list differences across modes within the same question/repeat: 0.
- Retrieval-list differences across repeats within a question: 0.
- Question/passage rank variations: 0. Missing full text for retrieved Q006-Q012 passage IDs: 0.
- `passages_for_annotation.csv` contains 35 unique `(question_id, passage_id)` pairs.
- All listed Q006-Q012 passages were deduplicated across modes and repeats; observed rank/page/document differences, if any, are represented with joined values.

## Encoding and corpus cautions

- U+FFFD replacement characters in saved answers: 0. U+2013 EN DASH characters in saved answers: 35. The packet is written as UTF-8 and preserves the decoded source text without punctuation repair.
- The en dash is present in some numeric ranges. A terminal may render it differently; the saved JSON decoded as UTF-8 and contains no U+FFFD in answers.
- Corpus: 22 source PDFs; 334 Stage 1 + 6006 supplemental = 6340 passages.
- No-extractable-text PDFs: Living-Well-eith-Type-2-with-updated-Pyramid-June-2017.pdf. Page extraction errors: [["allchapters.pdf", 480, "LimitReachedError"]]. No OCR was performed.
- The manifest has no authoritative source-type labels. `paper_inputs.md` categorizes by filename only; verify before describing the corpus as guidelines-only.
- Dataset limitations: single administrative encounter; no reliable chronology; diagnosis codes are not mapped by `IDS_mapping.csv`; lab categories are not numeric results; medication categories are not a verified current outpatient prescription list.
- Citation validity checks label membership only, not claim-level support. Refusal flags are heuristic and require human assessment.
