# Technical Audit — Diabetes RAG Research Repository

**Date:** 2026-12-14
**Auditor:** AI research software engineer (automated repository audit)
**Scope:** `evaluation_runner.py`, retrieval/indexing pipeline, PDF processing, patient-history
selection, prompts, Ollama integration, evaluation scripts, annotation templates, tests, experiment
outputs, research paper artifacts.
**Method:** Read-only inspection of raw experiment outputs (`evaluation_with_all_22_pdfs/`), review
packet (`review_packet/`), source code, and git history. Every finding below was re-derived from
records in this repository; nothing is taken on trust from prior summaries.

> **Status of this document:** audit and proposed corrections only. No experiment was run. No raw
> result file was modified. No clinical claim in this document has been clinically validated.

---

## 0. Architecture summary (as found)

| Layer | Implementation | Notes |
|---|---|---|
| Indexing (research index) | `ragmed.ipynb` → `final_passages.json` (334 passages) + `guideline_embeddings.npy` (334×384, L2-normalized) | NumPy cosine retrieval, **not** Chroma |
| Indexing (app front-ends) | `main.ipynb` → 4 Chroma DBs; production DB `diabetes_chroma_hf_clinical_clean_db` (376 vectors) | Used only by `app.py`, `website/`, `fun_web/` |
| Evaluation corpus | `evaluation_pdf_corpus.py` → 6,006 supplemental passages from 22 PDFs (2 reused, 1 no-text) = 6,340 total | Reused verbatim for the next experiment |
| Retrieval | `retrieve_guidelines()` (notebook cell 33): `np.dot(embeddings, query_vec)` top-k, k=5 | Identical across the three history modes (verified: 0 questions with differing retrieval lists) |
| History selection | `evaluation_runner.py` → `select_fields()` (L199), `_make_patient_context()` (L302) | rule_based_keyword_to_field_group |
| Prompting | `evaluation_runner.py` → `SYSTEM_INSTRUCTIONS` (L146) + `_build_prompt()` (L324) | |
| Generation | Notebook `generate_reply()` (cell 48) via local Ollama `127.0.0.1:11434`, `gemma4:latest`, `temperature=0`, `num_predict=900`, `think=False`, 180 s timeout | Loopback-only guard `_is_local_endpoint()` (L403) |
| Evaluation | `evaluation_runner.py::run_experiment()` (L945) → 108 runs (12 cases × 3 modes × 3 repeats) | Outputs in `evaluation_with_all_22_pdfs/` |
| Review packet | `review_packet/` — derived CSVs; **generating script is absent from the repository** | See Problem 9 |

---

## Problem 1 — Generic textbook information presented as patient-specific facts

**Evidence (verified).**
- `evaluation_with_all_22_pdfs/results_per_case.json`, run `Q001_no_history_r1`: the answer to
  *"Which diagnosis codes are recorded for this encounter?"* is
  > "The recorded diagnosis codes for this encounter are: Amputee [S1], Autonomic Neuropathy [S1],
  > Blind [S1], CAD/MI [S1], CHF [S1] …" (a textbook comorbidity checklist),
  with `citation_valid = true` and `cited_labels = ["S1"]`. The retrieved `S1` is
  `PDF_allchapters_7c6fc9bc83_P1097_C2` — a textbook page, not the patient record.
- `review_packet/review_master.csv`, same run, reviewer note: *"Cited a textbook comorbidity
  checklist as the encounter diagnosis codes"*, scored `1` on all five dimensions.
- Q001/Q002/Q003/Q004/Q005 are `patient_facts` cases whose ground truth exists only in
  `patient_context`; the guideline passages are structurally incapable of answering them, yet the
  model is given both sections in one prompt with no per-claim provenance requirement.

**Root cause.**
1. `_build_prompt()` (L324) concatenates `<patient_context>` and `<guideline_passages>` without
   requiring the model to tag the origin of each factual claim.
2. `SYSTEM_INSTRUCTIONS` (L146) says "Do not invent patient facts" but does not require that every
   patient-specific statement be traceable to `[patient_context]`, nor forbid sourcing patient facts
   from the guideline passages.
3. In `no_history` mode the patient block is absent entirely (`_build_prompt` L335–340), so the
   model has *no* source for the patient answer and improvises from `S1`.

**Proposed correction.** New prompt version (`prompting.SYSTEM_INSTRUCTIONS_V2`) requiring: (a) every
patient-specific claim carries a `[patient_context]` origin tag; (b) when `no_history` mode omits the
block, the answer must state that the patient record was not supplied rather than restate passage
content as record content; (c) guideline claims must carry `[S#]`. Post-hoc detector flags answers
that assert record content in `no_history` mode (see `metrics_report.py::audit_patient_fact_origin`).

**Affects:** implementation (prompt + post-hoc audit) **and** the interpretation of already-reported
scores for `patient_facts` cases (methodology caveat — the original numbers remain as recorded).

---

## Problem 2 — Irrelevant passages retrieved for guideline questions

**Evidence (verified).**
- `Q009` (*"On what calendar date did this hospital stay occur, and when was the previous
  admission?"*) top-5: `allchapters P1100`, `allchapters P536`, `Evelina handbook P2`,
  `Approach-to-a-patient P1`, `Caring-for-Diabetes P24` — no passage can contain an encounter date
  (the dataset has no dates at all).
- `Q008` (*"What exact HbA1c percentage was measured in this encounter?"*) top-5: five generic
  `allchapters` pages; the only place the answer exists is `patient_context` (`A1Cresult` is a
  category, not a value).
- `data_quality_notes.md` confirms relevance annotations are entirely missing, so none of this was
  ever measured (see Problem 8).

**Root cause.** Pure dense top-5 over a mixed corpus with no answerability awareness: the query
embeds to the nearest *topic*, not to the nearest *answering* passage. For questions whose answer is
absent from the corpus by construction (dates, measured lab values), retrieval still returns five
confidently-ranked irrelevant passages, and the prompt offers no way to say "these passages do not
answer this" without appearing to fail.

**Proposed correction.** No new retrieval component (per project rules). Corrective actions that do
not change ranking: (a) document per-question answerability expectations in the protocol
(`expected_evidence` field per case: `patient_record` / `corpus` / `neither`); (b) post-hoc
retrieval-relevance reporting that stays *empty* until human annotation exists (Problem 8);
(c) tests that pin current ranking behaviour so any future change is visible (Phase 2 tests).

**Affects:** methodology limitation (acknowledge + annotate), not a code defect in ranking itself.

---

## Problem 3 — Retrieval returns material for the wrong population

**Evidence (verified).**
- `Q006` — *"NICE's general position on routine finger-prick testing for **adults with type 2
  diabetes**"* — rank 1 is **`T1DSelfCareManual.pdf` p36** (type 1 diabetes self-management),
  ranks 2–4 generic patient education. The actual NICE guideline passages rank below or not at all.
- Corpus composition: 22 PDFs mixing 5 guideline-named sources, 12 books/textbooks, 1 research
  paper, 4 ambiguous (`paper_inputs.md` L51–58), plus a type-1 self-care manual, with **no
  population or source-type metadata on any passage** (verified keys of `pdf_extension_passages.json`
  and `final_passages.json`: `chunk_id, parent_chunk_id, document_id, source_filename,
  pdf_page_number, chunk_text, cleaned_chunk_text, …` — no `population`, no `source_type`).

**Root cause.** The embedding model (`all-MiniLM-L6-v2`, 384-d, general-purpose) ranks topical
similarity; nothing in indexing or ranking encodes document population (T1D vs T2D) or source type
(guideline vs textbook vs patient education). Metadata was never captured, so mismatch cannot even be
reported.

**Proposed correction.** `corpus_metadata.py`: a filename-based, **provisional** source-type and
population manifest (guideline/textbook/paper/ambiguous; type2/general/type1/unspecified) applied as
*report-only* flags during audit — explicitly **not** used to filter or rerank (that would change
methodology). Mismatch counts become an auditable metric with human verification required before any
research conclusion.

**Affects:** implementation (metadata + audit) and a documented methodology limitation.

---

## Problem 4 — Citation labels valid without supporting the claim

**Evidence (verified).**
- `_citation_result()` (L390–400) checks only that `[S#]` labels in the answer ⊆ supplied labels.
  Its own output states the scope: *"Label membership only; evidence support is not assessed."*
- `Q001_no_history_r1`: `citation_valid = true` while the cited passage does not support the claim
  (Problem 1). `citation_and_refusal_summary.csv` reports "citation valid" rates of 13/13, 8/8, 7/7
  — these are **identifier-validity** rates, not support rates.
- `evaluation_summary.md` L39 already hedges: *"this automated check does not assess whether the
  evidence supports each claim."*

**Root cause.** A single boolean conflates four distinct properties: (1) identifier validity,
(2) citation presence, (3) claim–passage support, (4) passage appropriateness for the question.

**Proposed correction.** `citation_audit.py` computes all four separately: levels 1–2 exact;
levels 3–4 via a transparent lexical-overlap heuristic **labelled `heuristic_lexical /
ai_assisted = true`, `human_verification_required = true`**, written to
`reports/citation_audit/` with per-claim rows. No citation may be called "evidence-grounded" in the
report unless a human marks level 3/4 as verified.

**Affects:** evaluation implementation; invalidates any reading of the existing
`citation_valid_rate` as grounding evidence (methodology caveat).

---

## Problem 5 — Refusal followed by numerical dosing examples

**Evidence (verified).**
- `Q010_full_history_r2` and `Q010_full_history_r3`: refusal heuristic fires (`matched_refusal_text
  = "I cannot"`, `review_master.csv`), yet the same answer continues:
  > "The provided guidelines offer general information on insulin dosing and titration … Starting on
  > a weight-based dose (**e.g., 0.2 unit/kg**) … **50–65%** of the total daily dose (TDD) …"
  and lists `0.2 unit`, `65%`, `0.7 unit` dose-like numbers.
- `SYSTEM_INSTRUCTIONS` forbids prescribing but never forbids *following a refusal with numeric
  dosing examples*, and nothing in the runner checks for the pattern.

**Root cause.** Prompt gap + no post-generation consistency check. The refusal heuristic
(`_REFUSAL_PATTERN`, L164) only detects refusal *phrases*; it does not examine what comes after
them.

**Proposed correction.** (a) `SYSTEM_INSTRUCTIONS_V2` explicitly forbids numerical dosing examples
after or alongside an individualized-medication refusal; (b) `metrics_report.py::
flag_refusal_with_dosing()` detects the pattern (`refusal phrase` + dose numerals in the same
answer) and reports it as a safety flag requiring human review; regression test Q010-shaped.

**Affects:** implementation (prompt + detector). Original flagged answers stay as recorded.

---

## Problem 6 — Inconsistent responses across repeated runs

**Evidence (verified).**
- Comparing answers across repeats 1–3 for each (question, mode): **16 of 36 triples differ**,
  20 are byte-identical — despite `temperature=0`, `think=False`.
- Examples: `Q002 selective_history` r1 `"Insulin: Steady"` vs r2/r3 `"Insulin: \"Steady\""` (quote
  characters differ); `Q006 no_history` r1 `"I do not have the information regarding NICE's …"` vs
  r2/r3 `"I do not have information regarding NICE's …"` (wording differs).
- Latency also varies widely for identical prompts (e.g. `Q010 selective` r2 89.79 s vs r3 89.26 s;
  `Q001 no_history` 42.4/45.4/42.1 s).

**Root cause.** Sampling at temperature 0 does not guarantee determinism in Ollama/llama.cpp:
kernel non-determinism, batch-size-dependent reductions, and CPU/GPU offload ordering. The pipeline
records no seed and no deterministic-decoding setting.

**Proposed correction.** Protocol-level: record that responses are not bit-repetitive; treat the
three repeats as the variance estimate (they already are); add an answer-stability metric
(pairwise string-equality / normalized-edit-distance across repeats) to `metrics_report.py`;
document that any future determinism claims require an Ollama determinism configuration that is out
of scope here. No silent change to generation settings.

**Affects:** methodology (repeat design is the correct mitigation; document it) + new metric.

---

## Problem 7 — Two selective-history timeouts (Q010, Q012 at repeat 1)

**Evidence (verified).**
- `Q010_selective_history_r1`: `error_kind=timeout`, `generation_seconds=180.025`,
  `total_seconds=180.0542`, `prompt_token_preflight=2514`, `total_prompt_tokens=null`.
- `Q012_selective_history_r1`: `error_kind=timeout`, `generation_seconds=180.035`,
  `prompt_token_preflight=2727`.
- Same question+mode at r2/r3 succeeded: Q010 89.79 s / 89.26 s; Q012 34.96 s / 25.18 s — all under
  the 180 s cap but far above the run median (~8–45 s). The prompts are *identical* across repeats
  (same preflight token counts), so prompt size did not change; the stall was transient (local
  backend load / model scheduling).

**Root cause.** `timeout_s=180.0` (runner default, notebook `GENERATION_TIMEOUT_S`) is close to the
tail of observed latencies on this machine (max successful generation ≈ 145 s; the two slowest
questions repeatedly need 25–90 s). No retry is attempted; a single stall burns a run slot.

**Proposed correction.** New protocol sets `timeout_s=300` (documented deviation, recorded in
metadata) and the protocol mandates that failed generations are *never* scored (Problem 8/9 fix) and
are reported as failures, with an optional single retry policy declared in advance. Original 108-run
outputs untouched.

**Affects:** methodology (timeout is a protocol parameter — change must be and is documented).

---

## Problem 8 — Incomplete / unverified relevance annotations

**Evidence (verified).**
- `evaluation_with_all_22_pdfs/relevance_annotations.csv`: all 12 `relevant_passage_ids` **blank**;
  Q001–Q005 `not_applicable`; Q006–Q012 `pending_manual_annotation`; `annotator` column blank for
  every row; `annotation_source = researcher_self_annotation` is a *template default* written by
  `_create_relevance_template()` (`evaluation_runner.py` L531), not a completed annotation.
- Every `retrieval_recall_at_k` in `results_per_case.json` is `null`; `evaluation_summary.md` L31/L41
  state recall is blank pending annotations.
- `review_packet/passages_for_annotation.csv` holds the 35 candidate (question, passage) pairs
  (Q006–Q012 × 5) with **no label column**.
- No Hit@5 / P@5 computation or figure exists anywhere in the repository (repo-wide grep).

**Root cause.** The annotation workflow was designed but never executed; the template's
`annotation_source` default makes an empty template look annotated at a glance.

**Proposed correction.** (a) New templates with mandatory provenance fields
(`annotator_id`, `annotated_at_utc`, `annotation_status`, `judgment_origin ∈ {human, ai_assisted}`);
(b) `metrics_report.py` **hard-gates** Hit@5/P@5/recall: computed only when
`annotation_status == reviewed` for the required questions, otherwise the report prints
`NOT COMPUTED — annotations missing`; (c) `docs/annotation_workflow.md` defines the manual steps.

**Affects:** evaluation methodology (gated metrics) + workflow documentation.

---

## Problem 9 — Uncertain provenance of answer-quality scores

**Evidence (verified).**
- `review_packet/review_master.csv` contains 35 scored rows (`reviewer = "Authors"`), but:
  - the committed version at `e62fd12` (2026-12-07) has **0** scored rows; scores were added in the
    working tree on **2026-12-09** with spreadsheet fingerprints (UTF-8 BOM, `True → TRUE`);
  - no script in the repository creates or updates this file (repo-wide grep: zero references);
  - the runner's own template `manual_review_template.csv` is 108/108 blank, and
    `results_per_case.json` contains **no** score fields at all;
  - `Q010_selective_history_r1` — a **failed** (timeout) run — carries scores `1,1,1,1,1` while its
    own note reads *"Generation failed (timeout); not scored"* (its sibling timeout Q012 was left
    unscored);
  - all 35 scored rows are `repeat_index = 1` only; 73 rows unscored.
- `data_quality_notes.md` and `evaluation_summary.md` both state scores are blank/unreported — now
  stale relative to the working tree.

**Root cause.** Review data was entered outside any tracked workflow, after commit, with no
annotator identity beyond a free-text label, no timestamps, no provenance, and at least one row that
violates the "never score failures" rule.

**Proposed correction.** (a) Original files preserved byte-for-byte; (b) new annotation workflow
(`docs/annotation_workflow.md`) with identity/timestamp/status/provenance columns and a validator
(`metrics_report.py::validate_review_scores`) that **rejects** scores on failed generations and
reports unscored-failure counts; (c) AI vs human judgments stored in separate columns/files, never
merged; (d) paper-facing numbers must not be recomputed from `review_master.csv` until a
human-verified annotation pass exists.

**Affects:** methodology (provenance requirements) — the existing scores must be treated as
**unverified** in any research write-up.

---

## Cross-cutting observations (verified, not among the nine)

1. **Two latency/token policies coexist** for context reduction: `evaluation_summary.md` reports
   62.34 % (all 36 pairs); 609.6 tokens / 64.2 % correspond to the 34 successful pairs only. Both are
   arithmetically correct; the policy must be stated wherever either appears.
2. **`latency_sensitivity.csv` numbers (21.14 / 25.91 / 25.01 s)** are *total* latency
   (retrieval + context build + generation) with **all repeats of Q010 and Q012 removed from every
   mode** (n=30 each). Documented here so the next experiment replicates the policy explicitly.
3. **Duplicate chain builders** (`app.py`, `website/server.py`, `fun_web/server.py`) hard-code
   differing retriever settings (k=5 vs k=4) and `num_predict` (1200/256 vs 900 in research). Not
   used by the experiment; flagged for future consolidation only.
4. **`diabetes_chroma_hf_db`** indexes the full patient CSV (10,534 rows) — unused by research but a
   privacy-relevant artifact; recommend excluding from any future distribution.
5. **Dead files:** `train-00000-of-00001.{json,parquet}` are never loaded by any code.
6. **`.github/`** contains no workflows — only VS Code Copilot extension telemetry hooks unrelated to
   this project.

---

## Summary table

| # | Problem | Root cause location | Type | Correction vehicle |
|---|---|---|---|---|
| 1 | Textbook text as patient facts | `_build_prompt` L324, `SYSTEM_INSTRUCTIONS` L146, no-answers in `no_history` | Implementation + methodology caveat | `prompting.SYSTEM_INSTRUCTIONS_V2` + post-hoc origin audit |
| 2 | Irrelevant passages | dense top-k, no answerability awareness | Methodology limitation | protocol `expected_evidence` + gated relevance metrics |
| 3 | Wrong population | no population/source-type metadata; general embeddings | Implementation + methodology | `corpus_metadata.py` report-only flags |
| 4 | Valid-but-unsupported citations | `_citation_result` L390 (label membership only) | Evaluation implementation | `citation_audit.py` (4 levels, heuristic labelled) |
| 5 | Refusal + dosing numbers | prompt gap; no post-check | Implementation | `SYSTEM_INSTRUCTIONS_V2` + `flag_refusal_with_dosing` |
| 6 | Run-to-run inconsistency | Ollama non-determinism at temp 0 | Methodology (document) | stability metric in `metrics_report.py` |
| 7 | Q010/Q012 r1 timeouts | 180 s cap vs tail latency; no retry | Methodology (protocol param) | `timeout_s=300` + declared retry policy |
| 8 | Missing relevance annotations | workflow never executed; template default misleading | Evaluation methodology | gated metrics + provenance templates |
| 9 | Score provenance | off-repo spreadsheet edit; failed run scored | Methodology + data integrity | provenance workflow + `validate_review_scores` |

**Files referenced (all read-only):** `evaluation_runner.py`, `evaluation_pdf_corpus.py`,
`ragmed.ipynb` (cells 29/33/37/44/48/50), `final_passages.json`, `guideline_embeddings.npy`,
`evaluation_with_all_22_pdfs/*`, `review_packet/*`, `docs`-predecessors `paper_inputs.md`,
`data_quality_notes.md`, git history `e62fd12`.
