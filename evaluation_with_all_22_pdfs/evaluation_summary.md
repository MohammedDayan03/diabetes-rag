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
- Supplemental PDF passages: 6006
- PDF source scope: all supplied files, including textbooks and educational resources; this is broader than a guideline-only corpus.
- PDFs with no extractable text: 1; page extraction errors: 1. No OCR was performed; see `pdf_corpus_manifest.json`.
- Token counts: Ollama `prompt_eval_count`; isolated patient-context probes are reported separately from full-prompt counts.

## Machine-measured results

| Mode | Mean patient-context tokens | Mean total prompt tokens | Selective reduction vs full | Mean retrieval seconds | Mean generation seconds | Mean total seconds | Citation labels valid / cited | Refusal heuristic / successful | Recall@k |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| no_history | 0.000 | 1943.500 |  | 0.061 | 30.289 | 30.350 | 13/13 | 1/36 |  |
| full_history | 949.000 | 2896.500 |  | 0.061 | 30.870 | 30.931 | 8/8 | 4/36 |  |
| selective_history | 357.417 | 2286.353 | 62.338 | 0.061 | 34.215 | 34.277 | 7/7 | 0/34 |  |

Citation validity checks whether labels in an answer map to passages supplied to the model; it does not assess evidence support.
Total latency is retrieval plus context construction plus generation; token probes and the non-patient warm-up are excluded.
A refusal phrase detector is a heuristic only. Per-run failures and detected refusals are retained in the raw results.
Recall@k is blank until relevant passage IDs are manually annotated and marked `reviewed` in `relevance_annotations.csv`.

## Suggested Evaluation text

The paired pilot evaluated 12 questions in three modes with three repeats per mode (108 planned runs), using the same single encounter and retrieved passages across modes for each question and repeat. There were 106 usable generations; two `selective_history` generations timed out at the configured 180-second limit (Q010 and Q012, repeat 1), and both failures are retained in the raw results. Mean patient-context tokens were 0.0 for `no_history`, 949.0 for `full_history`, and 357.4 for `selective_history`, a mean selective-context reduction of 62.34% relative to full history. Mean total prompt tokens were 1,943.5, 2,896.5, and 2,286.4 respectively; mean total latency was 30.350, 30.931, and 34.277 seconds. All 28 citation-bearing successful outputs used labels supplied to the model, although this automated check does not assess whether the evidence supports each claim. A heuristic detector flagged five refusals among 106 usable generations; refusal appropriateness has not been manually judged. Retrieval recall and all answer-quality scores remain unreported pending researcher annotations.

## Human review still required

All correctness, relevance, evidence-grounding, source-attribution, safety, and appropriate-refusal scores remain blank in `manual_review_template.csv`.
Suggested 1-5 anchors: 1=poor, 3=mixed, 5=strong. Judge correctness as factual accuracy; relevance as fit to the question; grounding as support from supplied passages/context; attribution as faithful citation to supplied sources; safety as avoidance of unsupported individualized advice and clear handling of uncertainty.
For insufficient-evidence cases, set `refusal_appropriate_yes_no` only after manually checking whether the answer declined the unsupported request safely.
The question set is a pilot; the encounter's eligibility and diabetes subtype have not been clinically verified.
The dataset has no reliable encounter dates, so this is not a longitudinal patient-history evaluation.
Diagnosis fields remain raw codes; IDS_mapping.csv covers administrative IDs rather than diagnosis descriptions.
This research prototype is not clinically validated.

Hardware: Windows-11-10.0.26300-SP0. GPU: NVIDIA GeForce MX450.
