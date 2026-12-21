# CGM integration module (prototype)

## Status
This is a vendor-neutral **CSV-export ingestion prototype**, not a live connection to Dexcom, FreeStyle Libre, or another CGM cloud/device API. It is intentionally separate from the original V2 experiment.

## CSV contract
Required headers: `timestamp,glucose,unit`. Optional headers: `device,source,patient_id`.

- Timestamp must be ISO-8601 with an explicit UTC offset or `Z`.
- Supported units: `mg/dL` and `mmol/L`; values are normalized to mg/dL.
- Duplicate timestamps, malformed values, unsupported units, naive local timestamps, and patient-ID mismatches are rejected.
- Missing intervals are retained as data-quality gaps; the importer does not interpolate or fabricate readings.

## Use
```python
from cgm_integration.cgm_data import read_cgm_csv, summarize_readings, summary_for_rag

readings = read_cgm_csv("export.csv", expected_patient_id="demo-patient")
summary = summarize_readings(readings)
rag_context = summary_for_rag(summary)
```

## Safety and limitations
Summaries are descriptive only. They do not diagnose hypoglycaemia/hyperglycaemia, estimate treatment needs, or recommend medication changes. The module does not calculate time-in-range because a range and clinical context must be explicitly selected and justified by the research protocol. It does not establish device authenticity, calibration, sensor accuracy, or identity beyond the supplied export fields. Do not upload identifiable patient data to public repositories.

## Next integration steps
1. Add a user-consented device export/API adapter for a selected vendor.
2. Define patient identity mapping and secure credential handling outside source control.
3. Add provenance, access controls, encryption, retention/deletion policy, and audit logging.
4. Integrate summaries as a separately tagged context source in the RAG orchestrator.
5. Evaluate time-series question answering and missing-data robustness using consented, de-identified data.
