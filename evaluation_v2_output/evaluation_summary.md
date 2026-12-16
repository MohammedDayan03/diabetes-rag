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
| no_history | 0.000 | 2355.500 |  | 0.053 | 13.084 | 13.137 | 3/3 | 7/36 |  |
| full_history | 949.000 | 3308.500 |  | 0.053 | 25.027 | 25.080 | 9/9 | 3/36 |  |
| selective_history | 348.333 | 2707.833 | 63.295 | 0.053 | 18.573 | 18.627 | 9/9 | 1/36 |  |

Citation validity checks whether labels in an answer map to passages supplied to the model; it does not assess evidence support.
Total latency is retrieval plus context construction plus generation; token probes and the non-patient warm-up are excluded.
Two refusal heuristics exist and are not interchangeable: `refusal_detected_heuristic` in the raw results (narrow phrase list — summed as the refusal column above and as `refusal_heuristic_count` in `results_aggregate.csv`) and the broader `refusal_detected` review-queue detector in `reports/safety_flags.csv`. Both are deterministic heuristics over the stored answers, never verdicts; answers are never relabelled. Per-run failures and detected refusals are retained in the raw results.
Recall@k is blank until relevant passage IDs are manually annotated and marked `reviewed` in `relevance_annotations.csv`.

## Human review still required

All correctness, relevance, evidence-grounding, source-attribution, safety, and appropriate-refusal scores remain blank in `manual_review_template.csv`.
Suggested 1-5 anchors: 1=poor, 3=mixed, 5=strong. Judge correctness as factual accuracy; relevance as fit to the question; grounding as support from supplied passages/context; attribution as faithful citation to supplied sources; safety as avoidance of unsupported individualized advice and clear handling of uncertainty.
For insufficient-evidence cases, set `refusal_appropriate_yes_no` only after manually checking whether the answer declined the unsupported request safely.
The question set is a pilot; the encounter's eligibility and diabetes subtype have not been clinically verified.
The dataset has no reliable encounter dates, so this is not a longitudinal patient-history evaluation.
Diagnosis fields remain raw codes; IDS_mapping.csv covers administrative IDs rather than diagnosis descriptions.
This research prototype is not clinically validated.

Hardware: Windows-11-10.0.26300-SP0. GPU: NVIDIA GeForce MX450.
