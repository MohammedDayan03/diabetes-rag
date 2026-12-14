# Improvement Report — Diabetes RAG Research Repository

**Date:** 2026-12-14 · **Scope:** audit → retrieval → history selection →
generation safety → citation validation → evaluation infrastructure → tests →
experiment readiness
**Ground rules observed:** original experiment and raw results preserved;
no fabricated results/annotations/reviewer identities; no AI→human label
conversion; no silent methodology changes; nothing pushed to GitHub; the full
experiment was **not** executed.

---

## 1. Problems discovered

Full evidence, source references, root causes and proposed corrections are in
**`docs/technical_audit.md`**. Summary of the nine independently verified
concerns:

| # | Concern | Verdict | Key evidence |
|---|---|---|---|
| 1 | Generic textbook text presented as patient facts | **Confirmed** | `Q001_no_history_r1` answers an encounter-diagnosis question with a textbook comorbidity checklist (`allchapters P1097`) and cites it `[S1]`; prompt has no per-claim origin rule |
| 2 | Irrelevant passages for guideline questions | **Confirmed** | `Q009` (calendar date) and `Q008` (exact HbA1c) top-5 contain no answering passage; corpus has no dates; never measured (see #8) |
| 3 | Wrong-population material | **Confirmed** | `Q006` (NICE, **type 2** adults) ranks `T1DSelfCareManual.pdf p36` first; no population/source-type metadata exists on any passage |
| 4 | Valid-but-unsupported citations | **Confirmed** | `_citation_result` checks label membership only (its own scope note says so); `citation_valid=true` on the #1 answer |
| 5 | Refusal followed by dosing numbers | **Confirmed** | `Q010_full_history_r2/r3`: "I cannot…" then `0.2 unit/kg`, `50–65%` TDD examples |
| 6 | Inconsistent repeats at temperature 0 | **Confirmed** | 16 of 36 (question, mode) answer-triples differ across repeats |
| 7 | Q010/Q012 selective r1 timeouts | **Confirmed** | `error_kind=timeout` at 180.0 s with identical prompts succeeding at 25–90 s on r2/r3 — 180 s cap vs observed tail, no retry |
| 8 | Incomplete/unverified relevance annotations | **Confirmed** | all `relevant_passage_ids` blank; Q006–Q012 `pending_manual_annotation`; `annotator` blank; all `retrieval_recall_at_k=null`; no Hit@5/P@5 code or figure exists anywhere in the repo |
| 9 | Uncertain score provenance | **Confirmed** | scores added to `review_master.csv` post-commit (2026-12-09) with spreadsheet fingerprints; no generating code; `reviewer="Authors"` only; **failed run `Q010_selective_history_r1` scored 1,1,1,1,1** against its own note "not scored" |

**Cross-cutting findings:** two context-reduction policies coexist (62.34 % all
36 pairs vs 64.2 % / 609.6 tokens on the 34 successful pairs — both
arithmetically correct, policy must be stated); latency figures 21.14/25.91/
25.01 s are *total* latency with **all repeats of Q010+Q012 excluded from every
mode** (n=30); `review_packet/` CSVs have no generating script in the repo.

## 2. Changes implemented

**New modules (all additive):**

| File | Purpose |
|---|---|
| `prompting.py` | Versioned prompts: `SYSTEM_INSTRUCTIONS_V1` byte-identical to the original (regression-tested); `SYSTEM_INSTRUCTIONS_V2` adds claim-origin rules (`[patient_context]` tags), explicit missing-information acknowledgement, and a ban on numerical dosing examples after refusal |
| `history_selection.py` | `select_fields_v2`: temporal-question guard (Q009 no longer padded with utilization fields; rationale states the record has no dates), matched-but-absent groups surfaced instead of silently dropped, `selector_version` recorded; `make_patient_context_v2` renders verbatim values via the original `_value_status` path |
| `retrieval.py` | Documented same-mathematics top-k (normalized dot product, **stable tie-break**), `query_construction()` proving the query is the raw question only (identical retrieval across modes), report-only population-mismatch audit; **no reranker, no new retrieval component** |
| `corpus_metadata.py` | Provisional filename-based source-type/population labels — **report-only, never used for ranking** (would change methodology); flags type-1 material for human review |
| `citation_audit.py` | Four separated levels: identifier validity / presence (deterministic) vs support / appropriateness (**AI-assisted lexical heuristics**, `human_verified` always blank); `evidence_grounded` is hard-coded to `null` — no code path can call a citation grounded |
| `metrics_report.py` | Completion rate (repeat + question units), successful-run means with excluded-run listing, **both** context-reduction policies side by side, latency by named policy, answer-stability metric, refusal-with-dosing flag, no-history origin flag, **hard gate** for Hit@5/P@5/recall (raises if bypassed), `validate_review_scores` rejecting scores on failed generations and missing provenance |
| `generation.py` | `generate_reply` extracted verbatim from notebook cell 48 (structured errors, never fabricates text) |
| `passage_cleaning.py` | The two pure cleaning functions extracted verbatim from cell 29 (the cell itself has side effects and is never executed) |
| `experiment_v2.py` | Launcher: dry-run by default, `--confirm` required; separate `evaluation_v2_output/`; corpus rebuilt and **verified field-by-field + per-source SHA-256 vs canonical manifest**; 7 protected files hashed before/after (abort on change); post-run reports into `reports/` |

**Modified:** `evaluation_runner.py` **only** with three keyword-only
opt-in parameters (`system_instructions`, `context_builder`,
`protocol_overrides`) whose **defaults reproduce the original behaviour
exactly** (regression-tested), plus a recorded `selector_version` per run.
Original prompt, selector, and aggregation code paths are unchanged.

**Documentation:** `docs/technical_audit.md`, `docs/annotation_workflow.md`,
`docs/experiment_protocol.md`, this report.
**Templates:** `templates/relevance_annotation_template_v2.csv`,
`templates/answer_review_template_v2.csv` (header-only — no invented labels).

## 3. Files modified / created

- **Modified (tracked):** `evaluation_runner.py` (the opt-ins above).
- **Modified (pre-existing, NOT by this work):** `review_packet/
  review_master.csv` (the 2026-12-09 post-commit score edit established in
  the audit — now covered by the launcher's hash protection);
  `diabetes_chroma_hf_clinical_clean_db/*` (modified state predates this
  session — file mtimes 2026-12-07 05:46, before the last commit; untouched
  here; leave or restore at your discretion).
- **Created:** 10 modules listed above, 9 new test files, 3 docs, 2 templates.
- **Not touched:** `evaluation_with_all_22_pdfs/*`, `ragmed.ipynb`,
  `review_packet/*`, all PDFs/data — verified by `git status` and the
  launcher's protected-hash mechanism.
- **Nothing pushed; no commits made.**

## 4–5. Tests performed, passed and failed

**Command:** `.\.venv\Scripts\python.exe -m unittest discover -s tests -v`
**Result: 129 run, 129 passed, 0 failed** (offline; no backend, no model, no
experiment output — all run records go to `tempfile` dirs).

| File | Tests | Covers |
|---|---|---|
| `test_evaluation_runner.py` (pre-existing) | 2 | original paired-run behaviour, blank score templates, recall recompute — **still passes after the `evaluation_runner.py` edit** |
| `test_prompting.py` | 9 | V1 byte-identity with original prompt; V2 origin/refusal/missing-info rules; no safety claims |
| `test_history_selection.py` | 19 | temporal guard, multi-field, no-match, absent-group reporting, mode invariants, exclusion rules, verbatim context rendering |
| `test_retrieval.py` | 18 | patient/guideline/missing-info queries, source metadata, reproducibility, stable ties, shape guards, population flags, manifest audit |
| `test_citation_audit.py` | 18 | all four levels, AI-assisted labelling, `evidence_grounded` never set, report columns blank |
| `test_safety_flags.py` | 10 | Q010-shaped refusal+dosing detection, clean refusal, no-history origin flag |
| `test_metrics_gates.py` | 25 | gate blocking/opening, compute-refusal, completion units, exclusion listing, **canonical-figure regression (591.5833/62.3375 % and 609.5588/64.2317 %, 106/108 completion)**, score validation, stability |
| `test_generation_and_timeout.py` | 7 | timeout/backend-unavailable/404/empty-response classification, settings fidelity |
| `test_experiment_v2_guards.py` | 16 | dry-run creates nothing, protocol constants, protected hashing, manifest-verification abort, original signature defaults |
| `test_experiment_v2_run.py` | 5 | offline end-to-end: V2 prompt reaches generator, protocol overrides recorded, legacy path unchanged, overwrite guard |

Failures found and fixed during development (reported for transparency):
bracketed/unbracketed label mismatch in `citation_audit`, inline-citation
sentence association, Windows path separators in hash keys, and three
over-strict test assertions. Final state: all green.

**Smoke test:** `experiment_v2.py` without flags — prints plan, exit 0,
creates no directory (verified). **The experiment itself was NOT run.**

## 6. Remaining limitations

1. **No relevance labels exist** → Hit@5, P@5, recall remain `NOT COMPUTED`
   until you complete Track A. They cannot be reconstructed from existing
   artifacts; the earlier "Hit@5 3/4, P@5 0.45" figures have **no source in
   this repository** and must not be reused.
2. **Answer-quality scores in `review_master.csv` remain unverified** —
   provenance unknown, one failed run scored. Treat as unusable for the paper
   until re-annotated under Track B.
3. **Citation support/appropriateness are AI-assisted heuristics** — lexical
   overlap only; they need human `human_verified` before any research claim.
4. **Population/source-type labels are provisional and filename-based**;
   report-only, unverified.
5. Single encounter (28236), single model, 12 questions — pilot scale; no
   clinical-safety claim is made or supported. The v2 safeguards are
   mitigations whose *effect* is unknown until the new run is measured.
6. Backend non-determinism at temperature 0 is documented, not solved.
7. Timeout change (180→300 s) is a protocol deviation that must appear in
   any methods section describing the new run.
8. `review_packet/` generating script is still absent; those CSVs remain
   non-reproducible artifacts (original data preserved as-is).

## 7. Commands to run the new experiment

```powershell
# 1) test suite (offline, ~3 s)
.\.venv\Scripts\python.exe -m unittest discover -s tests -v

# 2) dry run — prints the full plan, changes nothing
.\.venv\Scripts\python.exe experiment_v2.py

# 3) THE EXPERIMENT (only when you approve it)
.\.venv\Scripts\python.exe experiment_v2.py --confirm

# 4) reports appear automatically in
#    evaluation_v2_output\reports\
```

Prerequisites: project `.venv`, local Ollama with `gemma4:latest` running,
the 22 PDFs + `diabetic_data.csv` + `final_passages.json` +
`guideline_embeddings.npy` in the project root. Expect ~15–30 min for corpus
rebuild + 108 runs on the observed hardware (original run: ~55 min of
generation time at 180 s cap; 300 s cap only changes the ceiling).

## 8. Exact steps you must perform manually

1. **Review** `docs/technical_audit.md`, `docs/experiment_protocol.md`, and
   `git diff evaluation_runner.py`.
2. **Run the tests** (command 1) and confirm 129/129.
3. **Dry run** (command 2); read the printed plan.
4. **Approve and run** the experiment (command 3) — your explicit action.
5. **After the run:**
   - inspect `evaluation_v2_output\reports\safety_flags.csv` (rows are review
     prompts, not verdicts) and `answer_stability.json`;
   - complete **Track A** relevance annotations
     (`docs/annotation_workflow.md`) — only then compute Hit@5/P@5/recall;
   - complete **Track B** answer reviews with annotator ID + timestamp, never
     scoring failed runs, then run `validate_review_scores`;
   - fill `human_verified` for citation levels 3–4 where you judge support;
6. **Only after human verification** decide whether any paper number changes.
   The original tables' numbers stay as recorded until then.
7. Commit/push yourself when satisfied (I did not push anything).

## 9. Repository readiness verdict

**Ready for the next experiment — pending your review and approval.**

- Implementation: audited problems addressed with documented, opt-in changes;
  original code paths and outputs intact.
- Tests: 129/129 passing, including regressions for all nine concerns that
  are testable offline.
- Guardrails: no overwrite of original results, corpus identity verified,
  protected-file hashing, `--confirm` gate, metric gates, score validator.
- Not ready (by design): any *claim* of improved safety/retrieval quality —
  that requires the new run plus human annotation, which no code may fake.

**The exact command to run the next experiment:**

```powershell
.\.venv\Scripts\python.exe experiment_v2.py --confirm
```
