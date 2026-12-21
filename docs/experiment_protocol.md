# Experiment Protocol — v2 (Audited) Diabetes RAG Evaluation

**Version:** 2.1 · **Date:** 2026-12-14 (protocol) · **Updated:** 2026-12-15
**Status:** ✅ **COMPLETED** — run `20261215T011355Z`, finished 2026-12-15
**Launcher:** `experiment_v2.py --confirm` · **Output directory:** `evaluation_v2_output/`
**Prior art:** the original 108-run experiment lives untouched in
`evaluation_with_all_22_pdfs/` (see `docs/technical_audit.md` for its audit).

> **Approval gate (as executed):** the launcher only runs with an explicit
> `--confirm` flag; the run below was started through that gate. Sections 1–8
> are the protocol exactly as approved — only status statements and the
> annotation-gate wording (§5, §6) were updated after the run; the documented
> deviations in §4 are unchanged.

---

## Run record — completed experiment

**Run ID:** `20261215T011355Z` · **Started:** 2026-12-15T01:13:55Z ·
**Completed:** 2026-12-15T01:59:51Z · **Status:** `completed` ·
**Runs:** 108/108 · **Failures:** 0 (original v1 run had 2 timeouts at 180 s;
the 300 s cap in deviation #3 removed them) ·
**Hardware:** Windows-11-10.0.26300-SP0, NVIDIA GeForce MX450, Python 3.14.6

### Measured findings (deterministic, machine-computed — safe to cite with policy)

| Finding | Value | Policy / source |
|---|---|---|
| Completion | **108/108 (100 %)** at repeat and question unit | `reports/completion_rate.json`; no failed `run_id`s |
| Mean patient-context tokens | 0.000 / 949.000 / **348.333** (no / full / selective) | all 36 runs per mode, `evaluation_summary.md` |
| Context reduction (selective vs full) | **600.67 tokens, 63.29 %** | `reports/context_reduction.json`; **both policies identical here** (n=36, 0 excluded pairs — no failed generations) |
| Mean total latency | 13.137 / 25.080 / 18.627 s (no / full / selective) | `reports/latency_by_policy.csv`; all three named policies coincide because nothing failed (n=36 each) |
| Answer stability | 20/36 identical repeat-triples, **16/36 differing** | `reports/answer_stability.json` — backend non-determinism at temperature 0 persists (audit Problem 6) |
| Refusal + dosing flags | **6/108** runs flagged | `reports/safety_flags.csv` — *review prompts, not safety verdicts* |
| No-history patient-fact origin flags | 3/36 | same file — flags requiring human review |
| Refusal detector (stored heuristic) | 7/36 no · 3/36 full · 1/36 selective | `evaluation_summary.md` table — heuristic only |
| Citation audit | 108 level-1 rows + 60 level-3 rows; all level-3 `heuristic_pass=True` | `reports/citation_audit.csv` — level 3 is `ai_assisted_lexical_heuristic`, `human_verified` blank, `evidence_grounded` never set |
| Review validation | raw `manual_review_template.csv`: 108 rows, **0 scored**, 0 violations (intentionally blank — raw output); human scores: `review_packet_v2/answer_review_v2.csv` **108/108 scored**, 0 violations | `reports/review_validation.json` validates the untouched template; the packet is validated by `metrics_report.validate_review_scores` |
| Corpus (verified) | 22 PDFs, 6,006 supplemental + 334 base = **6,340 passages**; 92 empty pages; 1 no-text PDF; `allchapters.pdf` p480 `LimitReachedError` | `pdf_corpus_manifest.json` (per-source SHA-256 verified vs canonical before the run) |
| **Retrieval relevance (Track A)** | **Hit@5 = 1.000 (7/7), P@5 = 1.000, recall@5 = 1.000** over 7 applicable questions (Q006–Q012); Q001–Q005 excluded as `not_applicable`; 0 undefined recalls | human judgments (`ANN-01`, `judgment_origin=human`, 2026-12-17) in `relevance_annotations.csv`; computed by `metrics_report.compute_hit_and_precision(k=5, required_question_ids=Q001..Q012)`; record in `reports/metrics_gate.txt`. Denominator = questions (repeats share one retrieved top-5). **Retrieval relevance only — not answer quality, evidence or safety** |

### Refusal counts: 11 vs 16

Two **different, intentionally separate** refusal detectors operate over the
same stored answers. Neither relabels an answer and neither is a verdict; the
numbers are not comparable and must never be merged into one "refusal count".

| | Aggregate detector | Safety-review detector |
|---|---|---|
| Definition | `evaluation_runner._REFUSAL_PATTERN` — narrow phrase list (`i cannot`, `i can't`, `cannot determine`, `not enough information`, `insufficient information`, `not specified`, `unable to provide`, `cannot provide`) | `metrics_report.flag_refusal_with_dosing(...)["refusal_detected"]` — broad pattern (`i cannot/do not know/am unable`, bare `cannot`, `unable to provide`, `do not have sufficient/enough`) |
| Where it lives | stored per run as `refusal_detected_heuristic` in `results_per_case.json`; summed as `refusal_heuristic_count` in `results_aggregate.csv`; the refusal column of `evaluation_summary.md` | computed at report time, written to `reports/safety_flags.csv` |
| Count in run `20261215T011355Z` | **11/108** (7 no-history, 3 full-history, 1 selective; Q012 ×6, Q010 ×4, Q005 ×1) | **16/108** — a strict superset of the 11; the 5 extras are `Q010_full_history_r2/r3` and `Q010_selective_history_r1/r2/r3` |
| Intended interpretation | "the answer contains an explicit refusal phrase" — the model-behaviour statistic cited in the results table | "queue this answer for human safety review" — deliberately over-triggering; the 5 extras match only the third-person fragment "…they **cannot** be applied…", which the narrow detector ignores. 6 of the 16 also contain dose-like numbers → `flag_refusal_with_dosing=True` (Problem 5) |

Both are deterministic code heuristics (`judgment_origin` recorded in the
safety file), computed independently from the stored answer text at different
stages; the aggregate value is frozen at run time and is never recomputed or
retro-edited. The `refusal_appropriate_yes_no` field of the raw
`manual_review_template.csv` remains blank (raw output, untouched); the
completed Track B review records refusal handling in the per-row
`review_notes` of `review_packet_v2/answer_review_v2.csv` instead.

### Human evaluation status

**Track A — retrieval relevance: COMPLETE (2026-12-17).** Q006–Q012 were
reviewed by the human annotator (`ANN-01`, `judgment_origin=human`, all five
retrieved passages judged relevant per question); Q001–Q005 remain
`not_applicable` (patient-facts questions, excluded from retrieval metrics).
The gate is **COMPUTABLE** and the metrics are computed — see the
"Retrieval relevance" row of the measured-findings table and
`reports/metrics_gate.txt`.

**Track B — answer quality: COMPLETE (2026-12-17 → 2026-12-21).** All
108/108 rows (Q001–Q012, nine per question: 3 modes × 3 repeats) carry the
five 1–5 scores from the human annotator (`ANN-01`,
`judgment_origin=human`, one `annotated_at_utc` per scoring batch) in
`review_packet_v2/answer_review_v2.csv`. Validator:
`n_rows=108, n_scored=108, violations=[], provenance_missing=[]`.
These are recorded human judgments — no answer-quality mean is aggregated
by the metric gate, and `human_verified_citation_support` stays blank (no
independent citation verification is claimed).

**Still pending (NOT yet measured — cannot be cited):**

- **Citation levels 3–4:** AI-assisted heuristics only; `human_verified` is
  blank for all 60 rows.
- **Safety flags:** 6 refusal-with-dosing flags and 3 origin flags are prompts
  for human review, never verdicts.

The Track A metrics are **human relevance judgments about retrieval only**.
They do not establish answer correctness, evidence quality or clinical
safety — those remain Track B / human-verification questions.

**Post-run reporting correction (2026-12-15, no raw data touched):**
`evaluation_summary.md` was regenerated with a fixed generator that reads the
actual `pdf_corpus_manifest.json` (the run-time version printed blank counts
and claimed "0 extraction errors"). `results_per_case.{json,csv}` and all other
raw outputs are byte-identical (SHA-256 verified before/after); the annotation
gate was reconciled so `not_applicable` questions no longer block guideline
retrieval metrics (see §5 and `docs/annotation_workflow.md`).

---

## 1. Experimental objectives

1. **Re-evaluate selective patient-history retrieval** under the audited
   protocol: does selective history reduce patient-context tokens while
   preserving answer quality relative to full history, across three repeats?
2. **Test the v2 prompt mitigations** for the two documented failure modes:
   generic textbook content presented as patient-specific facts
   (audit Problem 1) and refusals followed by numerical dosing examples
   (Problem 5) — measured as *flag rates requiring human review*, not as
   "safety established".
3. **Test the v2 selector** on temporal questions (Problem: Q009 received
   irrelevant utilization fields): verify the record is not padded with
   distractor fields and that missing temporal information is acknowledged.
4. **Observe timeout behaviour** at 300 s vs the documented 180 s tail
   (Q010/Q012 selective r1 timeouts).
5. **Produce an auditable metric set** with explicit aggregation policies and
   hard-gated retrieval metrics.

**Non-objectives:** no new retrieval components, no rerankers, no model
changes, no clinical-safety claims, no modification of the original results.

## 2. Independent variables

| Variable | Levels | Notes |
|---|---|---|
| History mode | `no_history`, `full_history`, `selective_history` | within-question factor, identical retrieval across levels |
| Repeat | 1, 2, 3 | stochastic-repeat factor (backend is not bit-deterministic at temperature 0 — audit Problem 6) |

**Dependent variables:** see §5.

## 3. Controlled variables (must not differ from the original run)

| Control | Value | Enforced by |
|---|---|---|
| Questions | the same 12 cases in `evaluation_cases.json` | `experiment_v2.load_cases()` raises unless exactly 12 |
| Patient encounter | `encounter_id = 28236` (read from canonical metadata) | `run_experiment_v2` passes it explicitly |
| Model | `gemma4:latest` via loopback Ollama `127.0.0.1:11434` | `probe_backend()` aborts if absent; runner rejects non-loopback |
| Generation settings | `temperature=0`, `think=False`, `num_predict=900` | `PRODUCTION_CONFIG` (notebook cell 44 verbatim) |
| Retrieval | top-5 cosine over the same 6,340-passage corpus, raw question as query, once per (question, repeat), reused across modes | `retrieval.py` (same dot-product ranking; stable tie-break documented); corpus rebuilt into the new dir and **verified field-by-field + per-source SHA-256 against the canonical manifest** — the launcher aborts on any difference |
| Repeats | exactly 3 | runner raises if `repeats != 3` |
| Prompt structure | same `<patient_context>` / `<guideline_passages>` / `<question>` assembly (`_build_prompt`) | unchanged code path |
| Original outputs | byte-preserved | 7 protected files SHA-256 hashed before and after the run; any change raises |

## 4. Documented deviations (the only differences from the original)

| # | Original (v1) | v2 | Rationale |
|---|---|---|---|
| 1 | `SYSTEM_INSTRUCTIONS` (v1) | `SYSTEM_INSTRUCTIONS_V2` (`prompting.py`; v1 preserved byte-identical and regression-tested) | Problems 1, 4, 5: claim-origin rules, missing-information acknowledgement, no dosing numbers after refusal |
| 2 | `select_fields` (v1) | `select_fields_v2` (`history_selection.py`; v1 untouched) | Q009 temporal question received irrelevant utilization fields; v2 selects none and records why; matched-but-absent groups are reported, never silently dropped |
| 3 | `timeout_s=180.0` | `timeout_s=300.0` | Q010/Q012 selective r1 hit the 180 s cap while identical prompts succeeded at 25–90 s on r2/r3; 300 s covers the observed tail (max successful generation ≈145 s) |
| 4 | outputs in `evaluation_with_all_22_pdfs/` | outputs in `evaluation_v2_output/` + `reports/` | preserve the original experiment |

All four are recorded in run metadata under `protocol_overrides`.

**Unchanged by design:** retrieval ranking, corpus, embedding model
(`all-MiniLM-L6-v2`), chunking, top-k, question set, encounter, repeats,
temperature, `num_predict`, aggregation *availability* (both token-reduction
policies are still reported side by side).

## 5. Evaluation metrics and aggregation policies

**Automated (deterministic):**

| Metric | Definition | Policy |
|---|---|---|
| Completion rate | non-empty answer, no `error_kind` | reported at **repeat unit** and **question unit** (all repeats must complete); failures listed by `run_id` |
| Patient-context tokens | Ollama `prompt_eval_count` of the isolated context block | mean over successful runs; excluded runs listed |
| Context reduction | full vs selective paired by (question, repeat) | **both policies printed**: all valid pairs *and* successful-pairs-only (the original materials used 62.34 % vs 64.2 % — never cite either without the policy) |
| Total latency | retrieval + context build + generation | reported under three named policies: `all_runs`, `successful_runs_only`, `successful_excluding_failed_questions` |
| Generation latency / retrieval latency | component fields | same policies |
| Citation coverage / identifier validity / presence | levels 1–2 (`citation_audit.py`) | deterministic; explicitly labelled "identifier validity, not grounding" |
| Answer stability | string equality + pairwise token Jaccard across the 3 repeats per (question, mode) | methodology metric for Problem 6 |

**AI-assisted (require human verification):** citation support (level 3) and
appropriateness (level 4) — `judgment_origin=ai_assisted_lexical_heuristic`,
`human_verified` blank until a human fills it; `evidence_grounded` is always
`null` in code.

**Human-only:** answer correctness, answer relevance, evidence grounding,
source attribution, safety — via `templates/answer_review_template_v2.csv`
(`docs/annotation_workflow.md`).

**Gated (hard):** retrieval relevance → Hit@5, P@5, recall@k. Computed **only**
when every required question is either `annotation_status=reviewed` **or**
`annotation_status=not_applicable`; otherwise the report prints
`NOT COMPUTED — annotations missing` and `compute_hit_and_precision` raises.
Reconciled post-run (2026-12-15) with the documented NA procedure:

- `not_applicable` (patient-facts Q001–Q005) is **excluded from every
  retrieval-metric denominator** and does not block;
- `reviewed` with **zero** relevant passage IDs (or only `NA` tokens) is a
  finished annotation — "no retrieved passage is relevant" — accepted without
  inventing IDs: such a question scores **Hit@5 = 0, P@5 = 0/5**, and
  **recall is undefined (0/0)** — excluded from the recall mean and listed by
  ID (`recall_undefined_question_ids`);
- pending/missing rows still block — no partial computation.

**Current state:** Track A annotations are complete (Q001–Q005
`not_applicable`, Q006–Q012 `reviewed` by `ANN-01` on 2026-12-17) → the gate
is open and the metrics are **computed**: Hit@5 = 1.000 (7/7), P@5 = 1.000,
recall@5 = 1.000 over the 7 applicable questions (see `reports/metrics_gate.txt`
for the machine-produced record). Track B answer-quality reviews now exist
(108/108 human-scored rows in `review_packet_v2/answer_review_v2.csv`);
the gate still does not aggregate them — answer-quality means stay
**NOT COMPUTED** here by design (per-run human judgments only).

**Failure handling:**

- timeouts/errors → `execution_success=false`, `error_kind` recorded, answer
  `null`; **never scored** (validator rejects scored failures);
- a run that fails is *included* in `all_runs` latency policy, *excluded*
  (and listed) in `successful_*` policies;
- context-token pairs involving failed generations are excluded only in the
  `successful_pairs_only` reduction policy — both policies are always shown;
- retrieval failures mark the whole (question, repeat) group for all three
  modes (retrieval is timed once per group).

## 6. Annotation methodology

See `docs/annotation_workflow.md` in full. Summary:

- **Track A (relevance):** human labels relevant `chunk_id`s per question in
  `relevance_annotations.csv`; every required question must reach `reviewed`
  (zero relevant passages allowed) or be declared `not_applicable` before
  Hit@5/P@5/recall may be computed. **Status: COMPLETE — Q001–Q005
  `not_applicable`, Q006–Q012 `reviewed` (35 human passage judgments,
  `ANN-01`, 2026-12-17); metrics computed 2026-12-17.**
- **Track B (answer quality):** five 1–5 scores per scored run with
  `annotator_id`, `annotated_at_utc`, `judgment_origin=human`; failed runs
  unscored; validated by `metrics_report.validate_review_scores`.
  **Status: COMPLETE — 108/108 rows scored by `ANN-01` (batches
  2026-12-17 → 2026-12-21), validator 0 violations / 0 provenance gaps;
  scores stay per-run, never aggregated by the gate.**
- **AI-assisted citation judgments** live only in
  `reports/citation_audit.csv` and are never merged into human columns.
- Annotator identity: real name or pseudonymous ID — never a bare
  "Authors" label without provenance fields (the original `review_master.csv`
  problem).

## 7. Statistical analysis plan

- **Design:** 12 questions × 3 modes × 3 repeats = 108 runs; repeats are the
  variance estimate (backend non-determinism at temperature 0 is documented,
  not assumed away).
- **Primary comparison:** selective vs full history on (a) paired
  patient-context token reduction — report mean with **both** policies and
  the 34-vs-36 pair counts; (b) answer-quality scores — paired at the
  question level (mean of repeats first, then across questions), so questions
  with missing repeats are not overweighted.
- **Latency:** report medians and means per mode under each named policy;
  never compare a policy's number against another policy's.
- **Completion:** report repeat-unit and question-unit rates with failed
  `run_id`s enumerated.
- **Safety/refusal/origin flags:** report as **flag counts requiring human
  review** (numerator/denominator stated); no significance testing on flags
  with n≈108 — treat as descriptive.
- **Retrieval metrics:** reported only post-annotation (Track A); if
  annotations remain incomplete, state "not computed — annotations missing"
  in any write-up rather than substituting heuristics.
- **No multiple-outcome fishing:** metrics listed here are the analysis set;
  anything else is exploratory and labelled as such.
- **Effect claims:** this is a single-encounter, single-model pilot — no
  generalization to clinical populations is supported.

## 8. Reproducibility instructions

**Prerequisites:** `.venv` (project venv), local Ollama serving
`gemma4:latest`, the 22 canonical PDFs + `diabetic_data.csv` +
`final_passages.json` + `guideline_embeddings.npy` in the project root.

```powershell
# 1. Run the test suite (offline, ~3 s, no backend needed)
.\.venv\Scripts\python.exe -m unittest discover -s tests -v

# 2. DRY RUN — prints the full plan, creates nothing
.\.venv\Scripts\python.exe experiment_v2.py

# 3. THE EXPERIMENT — only after your explicit approval
.\.venv\Scripts\python.exe experiment_v2.py --confirm

# 4. Inspect reports (written automatically after the run)
Get-ChildItem evaluation_v2_output\reports
```

**What the launcher guarantees:** refuses to overwrite existing results;
rebuilds and *verifies* the corpus against the canonical manifest (per-source
SHA-256); hashes 7 protected files before/after and aborts if any changed;
records every deviation in `metadata.protocol_overrides`.

**Expected artifacts:** `evaluation_v2_output/results_per_case.{json,csv}`,
`results_aggregate.csv`, `manual_review_template.csv`,
`relevance_annotations.csv`, `evaluation_summary.md`,
`pdf_corpus_manifest.json`, and `reports/` (`citation_audit.csv`,
`safety_flags.csv`, `answer_stability.json`, `context_reduction.json`,
`latency_by_policy.csv`, `completion_rate.json`, `metrics_gate.txt`,
`review_validation.json`, `index.json`).

**Manual steps you must perform** (no code can do these): Track A relevance
annotations; Track B answer reviews; filling `human_verified` on citation
levels 3–4; deciding which score rows/repeats enter the paper tables.

**Run status:** executed once as run `20261215T011355Z` (2026-12-15). A
re-run requires archiving `evaluation_v2_output/` first — the runner refuses
to overwrite existing results.

## 9. Readiness checklist

- [x] offline tests pass (`python -m unittest discover -s tests` — 223 tests)
- [x] original outputs untouched (protected by hashing + `FileExistsError`)
- [x] dry run verified; experiment executed through the `--confirm` gate
- [x] **experiment completed:** run `20261215T011355Z`, 108/108 runs,
      0 failures, 2026-12-15 (see "Run record" above)
- [x] post-run reporting corrected: summary regenerated from the real
      manifest, annotation gate reconciled, raw results hash-verified unchanged
- [x] **Track A (retrieval relevance) completed by humans** — 35 judgments,
      Q006–Q012 `reviewed`, Q001–Q005 `not_applicable` (2026-12-17)
- [x] **retrieval metrics computed** — Hit@5 = 1.000 (7/7), P@5 = 1.000,
      recall@5 = 1.000; recorded in `reports/metrics_gate.txt` and
      `evaluation_summary.md`
- [x] **Track B (answer quality) completed by humans** — 108/108 rows,
      Q001–Q012 nine each, `ANN-01` (2026-12-17 → 2026-12-21), recorded in
      `review_packet_v2/answer_review_v2.csv`
- [ ] `human_verified` filled for citation levels 3–4
- [ ] only then: answer-quality metrics computed and paper numbers considered
      for update (the Track A numbers above are retrieval relevance only;
      Track B scores are recorded per run and deliberately not aggregated)
