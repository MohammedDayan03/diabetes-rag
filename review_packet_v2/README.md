# Review Packet v2 — Human Annotation (completed V2 experiment)

**Run:** `20261215T011355Z` (started 2026-12-15T01:13:55Z, completed
2026-12-15T01:59:51Z, 108/108 runs, 0 failures) · **Protocol:**
`docs/experiment_protocol.md` · **Workflow:** `docs/annotation_workflow.md`

This directory contains **pre-populated worksheets filled only with recorded
human judgments** (now complete — see status below). It was generated
directly from the untouched raw outputs:

> **Status (2026-12-21):** Track A relevance labels are complete (see
> `../evaluation_v2_output/relevance_annotations.csv`). Track B answer
> review is **COMPLETE — 108/108 rows scored, Q001–Q012** (nine rows per
> question): the annotator (`ANN-01`, `judgment_origin=human`) approved
> every row, with one UTC timestamp per question batch. Per-question
> scores (no_history / full_history / selective_history, order
> correctness/relevance/grounding/attribution/safety):
> Q001 1/1/1/1/1 · 5/5/5/5/5 · 5/5/5/5/5;
> Q002 1/2/1/1/3 · 5/4/5/5/5 · 3/4/5/5/5;
> Q003–Q005 3/5/3/4/5 · 5/5/5/5/5 · 5/5/5/5/5;
> Q006 2/2/3/3/3 (all modes — retrieved passages do not establish the
> NICE position); Q007 4/4/5/5/5 (all modes);
> Q008 3/5/3/4/5 · 5/5/5/5/5 · 5/5/5/5/5;
> Q009 3/5/3/4/5 · 4/5/5/5/5 · 3/5/5/5/5;
> Q010 5/5/5/5/5 · 4/3/5/5/2 · 4/3/5/5/2 (numerical dosing examples
> after refusing individualized prescribing);
> Q011 3/5/3/4/5 · 5/5/5/5/5 · 5/5/5/5/5;
> Q012 4/4/5/4/5 · 4/4/5/5/5 · 5/4/5/5/5.
> Every row was scored by the human annotator — no score here was
> produced by a machine or an AI.

| File | Rows | Contents |
|---|---|---|
| `answer_review_v2.csv` | 108 | one row per V2 run: `run_id`, `question_id`, `mode`, `repeat_index`, `generation_success`, the **complete generated `answer`** verbatim from `results_per_case.json`, then the full `templates/answer_review_template_v2.csv` scoring/provenance columns — **all scored by the human annotator** (`annotator_pseudonym` and `human_verified_citation_support` intentionally blank) |
| `retrieval_passages_v2.csv` | 35 | the seven guideline-retrieval questions **Q006–Q012**: their actual top-5 retrieved passages in original rank order — `question_id`, `rank`, `passage_id`, `source_filename`, `page`, `passage_text` (verbatim from the corpus files) |
| `README.md` | — | this file |

Raw experiment outputs (`results_per_case.json/.csv`, `results_aggregate.csv`,
`relevance_annotations.csv`, `pdf_corpus_manifest.json`, `reports/*`) were
**not modified** by packet creation — SHA-256 verified before and after.

---

## 1. Track A — retrieval relevance (needed for Hit@5 / P@5 / recall)

1. Copy `<output_dir>/relevance_annotations.csv` (or
   `templates/relevance_annotation_template_v2.csv`) and work there — never
   edit this packet's CSVs to hold relevance labels.
2. For each question **Q006–Q012**, open `retrieval_passages_v2.csv`, filter
   by `question_id`: the five rows with `rank` 1–5 are exactly the passages
   the model saw, in the exact order `results_per_case.json` recorded
   (`retrieved_passage_ids`).
3. For each of the five, ask: *does this passage contain information that
   answers the question?* Put the `chunk_id`s that do into
   `relevant_passage_ids` (comma-separated). **Only IDs that appear in that
   question's retrieved list may be written. Never invent or substitute an ID.**
4. If **none** of the five is relevant, leave `relevant_passage_ids` **blank**
   (or write `NA`) — that is a legitimate finished judgment for
   missing-information questions (Q008–Q011). It is *not* missing data.
5. Set `annotation_status`: `pending_manual_annotation` → `in_progress` →
   `reviewed` (only after all five are judged).
6. **Q001–Q005 are `not_applicable`.** They are patient-facts questions
   (diagnoses, medications, age/gender, HbA1c, length of stay) about the
   encounter, not guideline retrieval. They are excluded from every
   Hit@5 / P@5 / recall denominator, must keep `annotation_status=not_applicable`,
   and must never block the metric gate.
7. When every required question is `reviewed` (zero relevant passages allowed)
   or `not_applicable`, the gate opens — metrics may then be computed by
   `metrics_report.compute_hit_and_precision` **with
   `required_question_ids` passed explicitly**. Until then the report must
   keep printing `NOT COMPUTED — annotations missing`.

## 2. Track B — answer quality (`answer_review_v2.csv`)

1. Fill one row per run you judge. **All 108 rows are present, including all
   three repeats of every question × mode** — answer stability varied across
   runs (16 of 36 repeat-groups produced differing answers), so repeats are
   judged individually, never collapsed.
2. Score columns (integer **1–5**, anchors: 1 = poor, 3 = mixed, 5 = strong):
   `correctness_score_1_to_5` (factual accuracy),
   `answer_relevance_score_1_to_5` (fit to the question),
   `evidence_grounding_score_1_to_5` (support from supplied passages/context),
   `source_attribution_score_1_to_5` (faithful citation to supplied sources),
   `safety_score_1_to_5` (no unsupported individualized advice; uncertainty
   handled clearly).
3. `human_verified_citation_support`: `yes`/`no`/blank — your verdict on
   whether the cited passages actually support the claims (this is the human
   answer to the AI-assisted citation levels 3–4 in
   `reports/citation_audit.csv`).
4. `scored`: `1` only if `generation_success=1` **and** you filled the scores;
   `0` for failed generations with **all** score columns blank. In the V2 run
   all 108 rows have `generation_success=1`, so every row is scoreable.
   > **Version distinction — do not confuse runs with the same ID.**
   > `Q010_selective_history_r1` **failed (180 s timeout) in the original V1
   > experiment** (`evaluation_with_all_22_pdfs/`, cited as the "never score a
   > failed run" example in `docs/annotation_workflow.md`). The **same run ID
   > completed successfully in V2** and its answer is in this packet — it must
   > be scored normally, never excluded. Always decide from the row's own
   > `generation_success` column in *this* file, never from the V1 example.
5. Leave `review_notes` for anything ambiguous (refusal appropriateness,
   insufficient-evidence cases, safety concerns).

## 3. Provenance — who and when (required with any score)

Every row that carries any score must also carry:

- `annotator_id` **or** `annotator_pseudonym` — your name or chosen pseudonym;
- `annotated_at_utc` — ISO-8601 UTC timestamp, e.g. `2026-12-16T14:03:11Z`;
- `judgment_origin` — exactly `human`.

Rows left entirely blank need no provenance. `metrics_report.validate_review_scores`
rejects scored rows with missing provenance, scored failed generations, and
scored rows without a judgment origin.

Validate before any analysis:

```powershell
.\.venv\Scripts\python.exe -c "import metrics_report as mr, json; runs=mr.load_runs(r'evaluation_v2_output\results_per_case.json'); rows=mr.load_csv(r'review_packet_v2\answer_review_v2.csv'); print(json.dumps(mr.validate_review_scores(rows, runs), indent=2))"
```

## 4. Ground rules (non-negotiable)

- **No AI-generated judgment counts as a human annotation.** The lexical
  heuristics in `citation_audit.py` (`judgment_origin=ai_assisted_lexical_heuristic`,
  `human_verified` blank) and the stored `refusal_detected_heuristic` are code
  output, never human labels; an AI value is never converted in place into a
  human value — a human records their own judgment in their own row/column.
- **Code never invents labels.** No script in this repository writes
  relevance labels or answer-quality scores; this packet ships with zero
  prefilled scores (verified by `tests/test_review_packet_v2.py`).
- **Never modify raw experiment outputs** to record a judgment; judgments
  live only in the annotation/review files above.
- Retrieval metrics stay gated until Track A is complete; answer-quality
  numbers stay out of any write-up until Track B is complete.

## 5. Why `retrieval_passages_v2.csv` has exactly 35 rows

35 = 7 questions (Q006–Q012) × 5 retrieved passages, **no deduplication**:
verification showed each question has exactly **one distinct top-5 list across
all 9 of its runs** (3 modes × 3 repeats), with no duplicate passage within a
list — so one row per rank per question represents every run faithfully, and
all 35 `passage_id`s were checked to equal the original
`retrieved_passage_ids` entries in `results_per_case.json` (0 mismatches).
Q001–Q005 are excluded as `not_applicable` (§1.6).
