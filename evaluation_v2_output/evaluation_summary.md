# Evaluation run summary

This pilot reused the saved passage and embedding artifacts and the notebook's existing retrieval and generation functions.
All patient-context requests were restricted to the configured loopback Ollama endpoint.

## Run configuration

- Model: `gemma4:latest`
- Retrieval top-k: 5
- Repeats per case and mode: 3
- Cases: 12
- Encounter scope: one encounter; no visit chronology was available.
- Selective method: transparent keyword-to-field-group rules.
- PDF source files considered: 22
- Supplemental PDF passages: 6,006
- Combined passages: 6,340 (334 base + 6,006 supplemental)
- Empty pages across sources: 92
- PDF source scope: all supplied files, including textbooks and educational resources; this is broader than a guideline-only corpus.
- PDFs with no extractable text: 1 — Living-Well-eith-Type-2-with-updated-Pyramid-June-2017.pdf
- Page extraction errors: 1 — allchapters.pdf page 480: LimitReachedError. No OCR was performed; see `pdf_corpus_manifest.json`.
- Token counts: Ollama `prompt_eval_count`; isolated patient-context probes are reported separately from full-prompt counts.

## Machine-measured results

| Mode | Mean patient-context tokens | Mean total prompt tokens | Selective reduction vs full | Mean retrieval seconds | Mean generation seconds | Mean total seconds | Citation labels valid / cited | Refusal heuristic / successful | Recall@k |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| no_history | 0.000 | 2355.500 |  | 0.053 | 13.084 | 13.137 | 3/3 | 7/36 | 1.000 |
| full_history | 949.000 | 3308.500 |  | 0.053 | 25.027 | 25.080 | 9/9 | 3/36 | 1.000 |
| selective_history | 348.333 | 2707.833 | 63.295 | 0.053 | 18.573 | 18.627 | 9/9 | 1/36 | 1.000 |

Citation validity checks whether labels in an answer map to passages supplied to the model; it does not assess evidence support.
Total latency is retrieval plus context construction plus generation; token probes and the non-patient warm-up are excluded.
Two refusal heuristics exist and are not interchangeable: `refusal_detected_heuristic` in the raw results (narrow phrase list — summed as the refusal column above and as `refusal_heuristic_count` in `results_aggregate.csv`) and the broader `refusal_detected` review-queue detector in `reports/safety_flags.csv`. Both are deterministic heuristics over the stored answers, never verdicts; answers are never relabelled. Per-run failures and detected refusals are retained in the raw results.
Retrieval relevance metrics — Hit@5 = 1.000 (7/7), P@5 = 1.000, recall@5 = 1.000 — are computed from the human annotations in `relevance_annotations.csv` (judgments of the retrieved top-5 only). Denominators: 7 applicable questions scored (Q006, Q007, Q008, Q009, Q010, Q011, Q012); Q001, Q002, Q003, Q004, Q005 excluded as `not_applicable` (patient-facts questions, outside guideline retrieval scope). No question had an empty relevance set. Every run of an applicable question shares the same retrieved top-5, so repeats do not multiply the denominator. Provenance of the judgments: annotator_id=ANN-01, annotated_at_utc=2026-12-17T01:55:40Z, judgment_origin=human. These are human relevance judgments about retrieval only — they do not establish answer correctness, evidence quality, or clinical safety; Track B answer-quality review is complete — 108/108 rows scored (see the Track B section below).

## Retrieval relevance per question (Track A, human judgments)

| Question | Hit@5 | P@5 | recall@5 | Relevant in top-5 / gold set |
|---|---:|---:|---:|---:|
| Q006 | 1 | 1.000 | 1.000 | 5 / 5 |
| Q007 | 1 | 1.000 | 1.000 | 5 / 5 |
| Q008 | 1 | 1.000 | 1.000 | 5 / 5 |
| Q009 | 1 | 1.000 | 1.000 | 5 / 5 |
| Q010 | 1 | 1.000 | 1.000 | 5 / 5 |
| Q011 | 1 | 1.000 | 1.000 | 5 / 5 |
| Q012 | 1 | 1.000 | 1.000 | 5 / 5 |
| **aggregate (n=7)** | **1.000** | **1.000** | **1.000** | — |

Excluded from every denominator (`not_applicable`, patient-facts questions): Q001, Q002, Q003, Q004, Q005.
Judgments: annotator_id=ANN-01, annotated_at_utc=2026-12-17T01:55:40Z, judgment_origin=human per `relevance_annotations.csv`; passage IDs are the retrieved top-5 recorded in `results_per_case.json` (no ID was invented or substituted).
Scope: retrieval relevance only. These numbers do not measure answer correctness, evidence grounding, source attribution or clinical safety — Track B answer-quality review is complete — 108/108 rows scored (see the Track B section below).

## Human answer-quality review (Track B, complete)

`review_packet_v2/answer_review_v2.csv` is fully scored: 108/108 rows scored across Q001–Q012 — nine rows per question (3 modes × 3 repeats).
Provenance: annotator_id=ANN-01; judgment_origin=human; annotated_at_utc one per scoring batch: 2026-12-17T13:38:45Z, 2026-12-17T16:28:05Z, 2026-12-19T11:38:57Z, 2026-12-21T04:07:26Z, 2026-12-21T04:15:28Z, 2026-12-21T04:17:37Z.
Dimensions scored 1–5 per run: correctness, answer relevance, evidence grounding, source attribution, safety (anchors 1=poor, 3=mixed, 5=strong); every row carries a concise `review_notes` rationale.
These are recorded human judgments, not computed metrics: no answer-quality mean is aggregated in this summary, `human_verified_citation_support` stays blank (no independent citation verification was claimed), and the raw `manual_review_template.csv` remains blank and untouched — scoring lives in the packet so raw experiment outputs stay immutable.
Scope: answer quality only; retrieval relevance is reported above (Track A).
The question set is a pilot; the encounter's eligibility and diabetes subtype have not been clinically verified.
The dataset has no reliable encounter dates, so this is not a longitudinal patient-history evaluation.
Diagnosis fields remain raw codes; IDS_mapping.csv covers administrative IDs rather than diagnosis descriptions.
This research prototype is not clinically validated.

Hardware: Windows-11-10.0.26300-SP0. GPU: NVIDIA GeForce MX450.
