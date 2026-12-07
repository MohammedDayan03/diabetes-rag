# Paper inputs from completed evaluation

## Model, generation, and retrieval

- Project: “Selective Patient-History Retrieval for Evidence-Grounded RAG-Based Diabetes Care.”
- Encounter label: `EVAL-1`; raw encounter and patient identifiers are omitted.
- Generation model: `gemma4:latest`.
- Backend: local Ollama loopback endpoint `http://127.0.0.1:11434`.
- Recorded generation settings: `temperature=0`, `think=False`, `num_predict=900` (generation-token cap).
- `top_p`: MISSING (not recorded).
- Context window: 131072 tokens.
- Generation timeout: 180 s configured in the saved notebook wrapper; timeout is not stored as a results-JSON metadata field. Observed timeout elapsed values were 180.025 s and 180.035 s.
- Retrieval: top-k 5; cosine/dot-product similarity with normalized embeddings; `sentence-transformers/all-MiniLM-L6-v2`, 384 dimensions.
- Corpus size: 6340 passages (334 Stage 1 + 6006 supplemental PDF passages), from 22 PDFs.
- Token counts use Ollama `prompt_eval_count`, not an estimate. Patient-context counts use an isolated serialized context-block probe; total-prompt counts use the generation response. Probe calls and warm-up are excluded from run latency.
- Warm-up: attempted and succeeded; recorded duration 1.187 s; non-patient warm-up excluded from per-run timings.
- Retrieval is timed once per question/repeat and reused across the three modes.

## Encounter selection and context fields

- Encounter selection rule: first CSV-order row with age-band lower bound ≥20, primary `diag_1` beginning `250`, `diabetesMed=Yes`, and at least one medication category recorded or explicitly `No`. This does not clinically verify diabetes subtype or eligibility.
- One administrative encounter only; no reliable dates or longitudinal chronology are available.

- Full-history eligible fields (42):

`age, gender, race, weight, diag_1, diag_2, diag_3, number_diagnoses, metformin, repaglinide, nateglinide, chlorpropamide, glimepiride, acetohexamide, glipizide, glyburide, tolbutamide, pioglitazone, rosiglitazone, acarbose, miglitol, troglitazone, tolazamide, examide, citoglipton, insulin, glyburide-metformin, glipizide-metformin, glimepiride-pioglitazone, metformin-rosiglitazone, metformin-pioglitazone, change, diabetesMed, num_medications, A1Cresult, max_glu_serum, time_in_hospital, num_lab_procedures, num_procedures, number_outpatient, number_emergency, number_inpatient`

- Explicitly excluded fields: `encounter_id`, `patient_nbr`, `admission_type_id`, `discharge_disposition_id`, `admission_source_id`, `payer_code`, `medical_specialty`, `readmitted`.
- `encounter_id` and `patient_nbr` are identifiers and excluded. Admission type/discharge/source IDs are administrative fields, not clinical field groups; `IDS_mapping.csv` maps these administrative IDs, not diagnosis codes. Per-field exclusion rationales for `payer_code`, `medical_specialty`, and `readmitted` are MISSING in the saved run metadata.
- Recorded dataset limitations: diagnosis values remain codes; medication columns are encounter categories, not a verified current outpatient medication list or dose/route/frequency; `A1Cresult` and `max_glu_serum` are categories, not numeric results.

## Rule-based selector

The method is recorded as `rule_based_keyword_to_field_group`. The selector case-insensitively matches listed word-boundary signals; any matched signal activates that field group.
- **demographics** → fields `age, gender, race, weight`; signals: `age`, `gender`, `sex`, `race`, `ethnicity`, `weight`, `demographic`.
- **diagnoses** → fields `diag_1, diag_2, diag_3, number_diagnoses`; signals: `diagnosis`, `diagnoses`, `diagnostic`, `comorbidity`, `comorbidities`, `condition`, `icd`, `ulcer`, `foot`, `complication`.
- **medications** → fields `metformin, repaglinide, nateglinide, chlorpropamide, glimepiride, acetohexamide, glipizide, glyburide, tolbutamide, pioglitazone, rosiglitazone, acarbose, miglitol, troglitazone, tolazamide, examide, citoglipton, insulin, glyburide-metformin, glipizide-metformin, glimepiride-pioglitazone, metformin-rosiglitazone, metformin-pioglitazone, change, diabetesMed, num_medications`; signals: `medication`, `medications`, `medicine`, `medicines`, `drug`, `drugs`, `insulin`, `metformin`, `diabetesmed`, `treatment`, `therapy`, `dose`, `dosage`, `prescription`, `prescribed`.
- **lab_result_categories** → fields `A1Cresult, max_glu_serum`; signals: `lab`, `laboratory`, `a1c`, `hba1c`, `hemoglobin a1c`, `glucose`, `blood sugar`, `serum`.
- **utilization** → fields `time_in_hospital, num_lab_procedures, num_procedures, number_outpatient, number_emergency, number_inpatient`; signals: `days in hospital`, `days hospitalized`, `hospital stay`, `length of stay`, `time in hospital`, `admission`, `readmission`, `inpatient`, `outpatient`, `emergency visit`, `utilization`, `number of procedures`.
- Fallback: if no signal matches, select no patient fields (`selected_fields=[]`). The serialized context still contains scope and dataset limitations, so token count can remain nonzero.

## Environment

- Python: `3.14.6`.
- OS/platform: `Windows-11-10.0.26300-SP0`.
- GPU: `NVIDIA GeForce MX450`.
- CPU: MISSING in saved metadata. RAM: MISSING in saved metadata.
- Package versions: MISSING in saved evaluation metadata; none are inferred.
- Endpoint was loopback (`127.0.0.1`); this packet does not use a remote generation service.

## PDF source-type inventory

The manifest has no authoritative type labels. The following counts are provisional filename-based classifications; verify document contents before describing the index as guideline-only.
- Guideline-named/NICE/WHO sources: **5**.
- Book/textbook/educational-resource-named sources: **12**.
- Research paper: **1**.
- Filenames ambiguous from name alone: **4**.
- No-extractable-text source: `Living-Well-eith-Type-2-with-updated-Pyramid-June-2017.pdf`; no OCR. Page 480 of `allchapters.pdf` has a `LimitReachedError`.
