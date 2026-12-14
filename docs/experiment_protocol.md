# Experiment Protocol — v2 (Audited) Diabetes RAG Evaluation

**Version:** 2.0 · **Date:** 2026-12-14 · **Status:** prepared, NOT yet run
**Launcher:** `experiment_v2.py` · **Output directory:** `evaluation_v2_output/`
**Prior art:** the original 108-run experiment lives untouched in
`evaluation_with_all_22_pdfs/` (see `docs/technical_audit.md` for its audit).

> **Approval gate:** the experiment executes only with an explicit
> `--confirm` flag. Running it without your approval is impossible through
> this launcher. Nothing in this document has been executed yet; no result in
> it is a measurement — all values are *design targets*, not findings.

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
when every required question has `annotation_status=reviewed` with non-empty
`relevant_passage_ids`; otherwise the report prints
`NOT COMPUTED — annotations missing` and `compute_hit_and_precision` raises.
**No relevance labels exist yet; these metrics will be absent unless you
perform Track A annotation.**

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
  `relevance_annotations.csv`; status must reach `reviewed` for all required
  questions before Hit@5/P@5/recall may be computed.
- **Track B (answer quality):** five 1–5 scores per scored run with
  `annotator_id`, `annotated_at_utc`, `judgment_origin=human`; failed runs
  unscored; validated by `metrics_report.validate_review_scores`.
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

## 9. Readiness checklist

- [x] 129 offline tests pass (`python -m unittest discover -s tests`)
- [x] original outputs untouched (protected by hashing + `FileExistsError`)
- [x] dry run verified; experiment requires `--confirm`
- [ ] you review `docs/technical_audit.md`, this protocol, and the diff
- [ ] you approve the run
- [ ] after run: annotation tracks A and B completed by humans
- [ ] only then: metrics computed and paper numbers considered for update
