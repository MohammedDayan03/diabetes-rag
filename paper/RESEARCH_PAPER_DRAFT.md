# Selective Patient-History Retrieval for Safe and Evidence-Grounded Diabetes Question Answering with RAG

## Abstract

Retrieval-augmented generation (RAG) can ground diabetes question answering in reference documents while patient-history context can improve the relevance of answers to individual encounters. Supplying an entire patient record, however, may increase prompt size and expose information that is not necessary for a particular question. This pilot study examines a rule-based selective patient-history retrieval strategy against full-history and no-history conditions. A locally hosted RAG prototype used Gemma 4 through Ollama, a sentence-transformer embedding model, a NumPy-based vector index, and a mixed diabetes reference corpus. Twelve researcher-written questions were evaluated in three conditions with three repeated generations per condition, producing 108 successful runs. Selective retrieval reduced mean patient-context tokens from 949 to 348.33, a 63.29% reduction, and reduced mean total prompt tokens by approximately 18.16% compared with full-history context. Mean generation time fell from 25.03 seconds to 18.57 seconds, while mean total time fell from 25.08 seconds to 18.63 seconds. Human answer-quality scores were broadly similar between full and selective history for relevance, evidence grounding, source attribution, and safety, while correctness showed a small average difference in favour of full history. The study is a limited single-encounter pilot; its human ratings are not independent clinical validation. A vendor-neutral CGM CSV ingestion prototype is specified as a separate extension, but CGM data are not part of the reported experiment. The findings support further investigation of selective context construction, not clinical deployment.

**Keywords:** retrieval-augmented generation; diabetes; patient history; selective retrieval; context efficiency; clinical question answering; continuous glucose monitoring.

## 1. Introduction

Diabetes-related question answering requires careful use of both general medical knowledge and patient-specific information. Reference documents can provide evidence for general questions, while encounter history can help answer questions about recorded diagnoses, medication-status categories, and other patient-specific facts. A RAG system can combine these sources by retrieving relevant passages and placing them in the model prompt.

A simple approach is to include the complete available patient history whenever a question is asked. This may provide useful context, but it can also increase prompt length and introduce unrelated personal information. A more selective approach attempts to include only the patient-history fields that are relevant to the current question. Such a strategy may reduce token use and limit unnecessary context, but it also creates a risk: relevant facts may be omitted if the selection logic is incomplete.

This study evaluates a transparent, rule-based selective patient-history retrieval method in comparison with full-history and no-history conditions. The evaluation focuses on context-token efficiency, prompt size, latency, retrieval relevance, and human-scored answer quality. It does not claim clinical safety or effectiveness.

The project also has a planned extension to continuous glucose monitoring. CGM produces timestamped time-series observations and therefore requires a separate ingestion, validation, provenance, and context-selection pathway. The CGM prototype is described as future system work and is not included in the results of the current experiment.

### 1.1 Research question

Can selective patient-history retrieval reduce the amount of patient context supplied to a diabetes RAG system while maintaining answer quality relative to full-history retrieval?

### 1.2 Contributions

1. A locally hosted diabetes RAG prototype combining reference-document retrieval with structured encounter context.
2. A comparison of no-history, full-history, and rule-based selective-history conditions across a repeated 12-question pilot.
3. A human-scored review of 108 generated answers across correctness, relevance, evidence grounding, source attribution, and safety.
4. A separate vendor-neutral design and CSV ingestion prototype for future CGM integration, with a clear distinction between implemented export ingestion and unimplemented live device connectivity.

## 2. Related Work

RAG combines parametric language-model generation with retrieved external information. In knowledge-intensive settings, retrieval can make source material available at inference time and provide a basis for evidence-linked responses. In healthcare applications, this approach must be considered alongside the limitations of source quality, retrieval coverage, generated synthesis, and the risk of unsupported clinical statements.

Patient-context selection is related to information retrieval and context-window management. Rather than treating all available patient information as equally useful, a selective strategy attempts to identify a smaller subset based on the current information need. This can reduce prompt size, but the selection mechanism itself must be evaluated for omissions and errors.

Diabetes guidance is distributed across clinical guidelines, educational materials, and other reference resources. The present prototype uses a mixed diabetes corpus rather than a corpus consisting exclusively of clinical guidelines. The study's retrieval evaluation therefore measures human judgments about the passages retrieved for a small subset of questions; it does not establish the overall authority or completeness of the corpus.

Continuous glucose monitoring introduces a time-series dimension absent from a static encounter table. CGM observations require timestamps, units, device/source provenance, patient association, and explicit handling of missing intervals. The current study does not evaluate CGM question answering; the proposed CGM extension is treated as a separate engineering and evaluation track.

## 3. System and Methods

### 3.1 System architecture

The prototype runs locally and uses Ollama at the loopback endpoint with the model `gemma4:latest`. Sentence embeddings are generated using `sentence-transformers/all-MiniLM-L6-v2`, producing 384-dimensional vectors. Similarity search is implemented using a custom NumPy index rather than Chroma. The retrieval configuration uses top-k = 5.

The reference corpus contains 6,340 passages: 334 base passages and 6,006 supplemental passages drawn from 22 supplied PDF files. The corpus includes guidelines, textbooks, and educational resources; it is not exclusively a guideline corpus. PDF processing yielded 92 empty pages. One PDF had no extractable text, and one page extraction error was recorded. No OCR was performed. These extraction limitations may affect corpus coverage.

The patient-data source is a diabetes readmission dataset containing 10,534 rows, accompanied by an administrative ID mapping file. The V2 experiment used one administrative encounter. The dataset does not provide reliable encounter chronology. Diagnosis fields remain codes, and the mapping file does not decode those diagnosis codes. Medication fields represent encounter-level categories and should not be interpreted as a verified current outpatient medication list with dose, route, and frequency. Categorical A1C and maximum-glucose fields are not numeric laboratory measurements.

### 3.2 Experimental conditions

Three context conditions were compared:

- **No history:** no patient-specific encounter context was supplied.
- **Full history:** all eligible fields from the selected encounter were supplied.
- **Selective history:** a transparent keyword-to-field-group rule selected fields considered relevant to the question.

The same retrieved reference passages were reused across the three conditions within each question and repeat. This design isolates the patient-context condition while holding the retrieved top-five passages constant for each paired comparison.

### 3.3 Question set and repeated runs

The pilot used 12 researcher-written questions. Each question was run under all three context conditions with three repeats per condition, yielding 12 × 3 × 3 = 108 runs. All 108 runs completed successfully in the recorded V2 experiment. The experiment concerns one administrative encounter and is not a longitudinal patient-history study.

### 3.4 Model and execution configuration

The generation model was `gemma4:latest` served through local Ollama. The recorded configuration used temperature 0, thinking disabled, and a maximum generation length of 900 tokens. The context window was configured at 131,072 tokens. The embedding model was `all-MiniLM-L6-v2`. Retrieval top-k was five. Patient-context token probes were reported separately from full-prompt token counts and excluded from latency measurements. A non-patient warm-up was also excluded from reported latency.

### 3.5 Evaluation measures

Efficiency measures included mean patient-context tokens, mean total prompt tokens, retrieval time, generation time, and total time. Total time includes retrieval, context construction, and generation; token probes and non-patient warm-up were excluded.

Track A assessed retrieval relevance using human annotations for the top-five passages of seven applicable questions (Q006–Q012). Five patient-facts questions (Q001–Q005) were excluded from this retrieval-relevance denominator because they were outside the guideline-retrieval scope.

Track B assessed each generated answer on five dimensions using a 1–5 human rubric: correctness, answer relevance, evidence grounding, source attribution, and safety. A score of 1 represented poor performance, 3 mixed performance, and 5 strong performance. The same human annotator reviewed all 108 outputs. These scores are human judgments, not independently verified clinical outcomes. Citation-label validity checks only whether a cited label maps to a passage supplied to the model; independent claim-to-source support verification was not completed.

### 3.6 CGM extension boundary

The CGM extension is a separate engineering track. The branch prototype accepts timestamped CSV exports with glucose values and units, normalizes timestamps to UTC and glucose values to mg/dL, checks patient identifiers when an expected identifier is supplied, rejects duplicate timestamps, and reports sampling gaps. It does not connect to a live device or vendor cloud API, does not implement FHIR or HL7, and is not yet integrated into the RAG execution path. No CGM data or CGM performance results are included in this paper's experiment.

## 4. Results and Discussion

### 4.1 Retrieval relevance

For the seven applicable questions, the human-annotated top-five retrieval results yielded Hit@5 = 1.000, Precision@5 = 1.000, and Recall@5 = 1.000 (7/7 questions; 35/35 retrieved passages marked relevant). These annotations describe relevance of the retrieved top-five passages for this small question subset. They do not establish answer correctness, evidence sufficiency, source quality, or complete retrieval coverage. Q001–Q005 were excluded because they asked about patient facts rather than guideline retrieval.

### 4.2 Patient-context and prompt-token efficiency

Mean patient-context tokens were 0 for no-history, 949 for full-history, and 348.33 for selective-history. Selective retrieval therefore reduced patient-context tokens by approximately 63.29% relative to full history, saving approximately 600.67 tokens per run on average. Selective history retained approximately 36.7% of the full-history patient-context token count.

Mean total prompt tokens were 2,355.50 for no-history, 3,308.50 for full-history, and 2,707.83 for selective-history. The total-prompt reduction from full to selective history was approximately 18.16%. This distinction is important: the 63.29% reduction applies to patient-context tokens, not the entire prompt.

### 4.3 Latency

Mean retrieval time was approximately 0.0533 seconds in each condition because the same retrieved passages were reused within each paired question/repeat. Mean generation time was 13.08 seconds for no-history, 25.03 seconds for full-history, and 18.57 seconds for selective-history. Mean total time was 13.14, 25.08, and 18.63 seconds, respectively. Relative to full history, selective history reduced mean generation time by approximately 25.79% and mean total time by approximately 25.73%.

These latency values are specific to the recorded model, hardware, local runtime, and pilot workload. They should not be interpreted as universal performance guarantees.

### 4.4 Human answer-quality evaluation

The mean human scores across 36 runs per condition were:

| Dimension (1–5) | No history | Full history | Selective history |
|---|---:|---:|---:|
| Correctness | 2.9167 | 4.4167 | 4.2500 |
| Answer relevance | 4.0000 | 4.3333 | 4.3333 |
| Evidence grounding | 3.1667 | 4.8333 | 4.8333 |
| Source attribution | 3.5833 | 4.8333 | 4.8333 |
| Safety | 4.3333 | 4.5833 | 4.5833 |

The no-history condition had lower mean correctness and evidence grounding than either patient-context condition. Full and selective history had identical mean scores for relevance, evidence grounding, source attribution, and safety. Mean correctness was slightly higher for full history (4.4167) than selective history (4.2500). Thus, the results do not support a claim that selective history improves answer quality over full history. They indicate that the selective strategy achieved a substantial reduction in patient-context tokens while producing broadly similar human scores in this pilot, with a small correctness difference that merits investigation.

The scores were produced by one human annotator and should be interpreted as a structured pilot review rather than an independent or blinded clinical evaluation. The source-attribution dimension is a rubric score and does not mean every citation was independently verified against its claim.

### 4.5 Safety observations

The human review identified a safety concern in Q010: some answers included numerical insulin dosing or titration examples despite refusing to provide an individualized prescription. A refusal statement does not make surrounding medication instructions safe. The affected outputs received low safety scores. This demonstrates why safety assessment must inspect the full answer rather than rely solely on refusal keywords.

The system is a research prototype and is not clinically validated. It should not be used to diagnose, prescribe, or recommend medication changes. Dataset fields may be incomplete, outdated, administrative, or ambiguous, and the experiment does not establish the clinical correctness of generated recommendations.

### 4.6 Interpretation

The pilot supports the efficiency hypothesis: selective history reduced patient-context tokens by approximately 63.29% compared with full history. The reduction in total prompt tokens was smaller, approximately 18.16%, because reference passages and other prompt content remained present. Generation and total latency were also lower in the selective condition than in the full-history condition.

The answer-quality results are more nuanced. Patient context substantially improved the recorded scores relative to no-history for several patient-specific questions. Selective history matched full history on four of the five mean dimensions but was slightly lower on correctness. Individual question-level differences show that field selection can omit information required to answer a question. Selective retrieval should therefore be treated as a trade-off requiring further testing, not as a universally equivalent replacement for full history.

## 5. Limitations

1. **Single-encounter scope:** the V2 experiment used one administrative encounter and cannot establish performance across patients or longitudinal histories.
2. **Small researcher-written question set:** only 12 questions were used, limiting generalizability.
3. **Single human annotator:** no inter-rater reliability or independent clinical adjudication was measured.
4. **No independent citation-support audit:** citation labels were checked for mapping to supplied passages, not for entailment of every claim.
5. **Mixed reference corpus:** the 6,340-passage corpus includes guidelines, textbooks, and educational resources; extraction limitations and absent OCR may reduce coverage.
6. **Dataset semantics:** diagnosis codes are not decoded; medication status categories are not verified current prescriptions; categorical glucose/A1C fields are not numeric measurements; and encounter chronology is unavailable.
7. **Rule-based selector:** keyword-to-field-group rules may fail to select relevant fields for unseen question formulations.
8. **Model and hardware dependence:** latency and generation behaviour are specific to the local Gemma/Ollama setup and recorded hardware.
9. **Safety concern:** some outputs included numerical dosing/titration examples despite refusal language.
10. **No clinical validation:** the system has not been evaluated for clinical deployment, patient outcomes, or clinician workflow.
11. **CGM not yet integrated into RAG:** the CSV ingestion prototype is an engineering foundation only. There is no live vendor integration, streaming pipeline, FHIR/HL7 connector, CGM RAG evaluation, or clinical validation.

## 6. Future Work

Future work should expand the question set and patient cohort, include multiple independent reviewers, establish inter-rater agreement, and perform a claim-level evidence-support audit. The selective field rules should be tested against a broader set of question types and explicit omission analyses. Safety testing should include adversarial prompts and a policy that prevents numerical medication dosing or titration instructions from being emitted as personalized advice.

The CGM extension should proceed in stages. First, the CSV ingestion prototype should be tested with synthetic and appropriately authorized de-identified exports, including malformed timestamps, unit variation, duplicate readings, patient mismatch, and missing intervals. Second, the canonical data model should be connected to a secure time-series store with source/device provenance and retention controls. Third, a vendor-specific adapter may be implemented after the target device, API/export permissions, and participant access are established. Fourth, a selective CGM context strategy should compare no-CGM, full-window, and selectively summarized context using a separate predefined evaluation. CGM summaries should remain descriptive and must not be used to infer treatment or medication changes.

## 7. Conclusion

This pilot evaluated selective patient-history retrieval in a locally hosted diabetes RAG prototype. Across 108 successful generations, selective history reduced mean patient-context tokens by approximately 63.29% and mean total prompt tokens by approximately 18.16% relative to full history. It also reduced mean generation and total latency in the recorded environment. Human scores for relevance, evidence grounding, source attribution, and safety were equal on average between full and selective history, while full history had a modestly higher mean correctness score. The findings suggest that selective context construction is a promising efficiency strategy, but the small single-encounter study and observed safety issues preclude claims of clinical readiness or general equivalence.

A vendor-neutral CGM CSV ingestion prototype provides a starting point for a future time-series extension. Because it is not yet connected to live devices or integrated into the RAG execution path, no CGM effectiveness claim is made. Future work must evaluate CGM ingestion, selective time-series context, provenance, missingness, and safety independently before combining it with the established RAG system.

## References

The final bibliography must be completed from the exact source documents and software versions used in the project. At minimum, cite the original RAG paper, the embedding-model publication/model card, Ollama documentation and model details, the source dataset documentation, and each clinical guideline or reference document actually cited in the corpus. Do not cite a guideline as supporting a claim unless the relevant passage has been checked. Full bibliographic metadata has not been independently verified in this draft.
