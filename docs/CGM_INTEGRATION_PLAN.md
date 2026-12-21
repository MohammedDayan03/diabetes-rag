# CGM integration plan and implementation boundary

## Objective
Extend the selective patient-history RAG prototype to optionally use continuous glucose monitoring (CGM) data while retaining source provenance, minimizing unnecessary personal data, and preventing the language model from treating sensor summaries as clinical instructions.

## Implemented in this branch
- Vendor-neutral CSV ingestion.
- ISO-8601 timestamp validation and UTC normalization.
- mg/dL and mmol/L normalization.
- Patient-ID matching when an expected identifier is supplied.
- Duplicate timestamp rejection and explicit sampling-gap reporting.
- Descriptive summary serialization for a future RAG context adapter.
- Unit tests for conversion, chronology, identity mismatch, duplicates, and summary output.

## Not implemented / not claimed
- No live Dexcom, Abbott FreeStyle Libre, Medtronic, or other vendor API connection.
- No OAuth/device authorization, FHIR server, HL7 feed, mobile app, or streaming ingestion.
- No validated clinical alerting, diagnosis, insulin dosing, or treatment recommendation.
- No clinical validation or real-world patient study.
- No integration into the current RAG question-answering execution path yet.

## Proposed architecture
1. **Source adapter:** vendor-specific export/API connector produces a canonical reading record.
2. **Validation boundary:** schema, units, timestamp offsets, patient mapping, duplicates, and plausible bounds are checked.
3. **Time-series store:** encrypted store keyed by pseudonymous patient identifier and timestamp, with source/device provenance and retention controls.
4. **Feature layer:** descriptive statistics and sampling-gap indicators; clinical metrics such as time-in-range only under an explicitly justified protocol.
5. **Selective context selector:** selects only the time window and summaries relevant to the user's question, not the entire stream.
6. **RAG layer:** combines selected CGM context with relevant patient-history fields and guideline passages; each context source remains separately labelled.
7. **Safety layer:** forbids autonomous diagnosis or medication adjustment and directs urgent symptoms/alerts to appropriate human clinical care pathways.
8. **Audit/evaluation:** records selected fields, time window, provenance, token cost, latency, answer quality, and safety review.

## Research evaluation plan
Compare:
- no CGM context;
- full-window CGM context;
- selectively summarized CGM context.

Use a consented, de-identified time-series dataset and a predefined question set. Report data completeness, missingness, duplicate rejection, unit-conversion correctness, patient matching, context tokens, total prompt tokens, latency, answer correctness, evidence grounding, and safety. Keep this evaluation separate from the existing 108-run static-encounter V2 results.

## Data governance
Use only data with a lawful basis and explicit participant consent/authorization where required. Never commit identifiable CGM exports, access tokens, refresh tokens, API keys, or raw patient records. Apply encryption in transit and at rest, least privilege, retention limits, deletion workflows, and access logging before handling real patient data.

## Device selection
Remain vendor-neutral until the study can select a device/source based on participant access, API/export permissions, geographic availability, consent, and reproducibility. CSV export is the first reproducible prototype interface; live API integration is a later milestone.
