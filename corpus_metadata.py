"""Report-only source metadata for the 22-PDF evaluation corpus.

Why this exists
---------------
Passages in ``final_passages.json`` and ``pdf_extension_passages.json`` carry no
source-type or population metadata, so population mismatches (e.g. a type-1
self-care manual ranked first for a type-2 guideline question) could not even be
reported — see docs/technical_audit.md Problem 3.

Design rules
------------
* Labels are **provisional and filename-based**. They are NOT verified document
  classifications; verify contents before describing any document authoritatively
  (the same caveat already recorded in review_packet/paper_inputs.md).
* Labels are **report-only**: they are never used to filter, boost, or rerank
  retrieval. Using them for ranking would change the experimental methodology
  and requires a new protocol.
* Any mismatch statistic produced with these flags is an *audit signal*
  requiring human verification before it supports a research conclusion.
"""

from __future__ import annotations

import json
from pathlib import Path

# provisional source type by exact source filename
SOURCE_TYPE = {
    "WHO-UCN-NCD-20.1-eng.pdf": "guideline",
    "type-2-diabetes-in-adults-management-pdf-1837338615493.pdf": "guideline",  # NICE NG28
    "ICMR_GuidelinesType2diabetes2018_0.pdf": "guideline",
    "BTN_D1_Diabetes Management guidelines.pdf": "guideline",
    "Guidelines_for_prevention_and_management_of_Diabetes.pdf": "guideline",
    "allchapters.pdf": "textbook",
    "International-Textbook-of-Diabetes-Mellitus.pdf": "textbook",
    "DM-and-Endo-Final.pdf": "textbook",
    "1533081_Caring for Diabetes_p1-261.pdf FINAL PDF.pdf": "patient_education",
    "DiabetesEducation.pdf": "patient_education",
    "Diabetes Care Booklet.pdf": "patient_education",
    "my-diabetes-handbook-Evelina-web.pdf": "patient_education",
    "T1DSelfCareManual.pdf": "patient_education",
    "Living-Well-eith-Type-2-with-updated-Pyramid-June-2017.pdf": "patient_education",
    "living-with-diabetes-step-by-step-hi-en.pdf": "patient_education",
    "Type_2 _Non-insulin_Patient_Resource_Book-combined.pdf": "patient_education",
    "DiabetesNonfictionGuides.pdf": "patient_education",
    "Approach to a patient with diabetes - Dr. V. Mohan.pdf": "lecture_notes",
    "Research_paper.pdf": "research_paper",
    "inter.pdf": "ambiguous",
    "dotn927374e9c01485102a46aabcd824f155.pdf": "ambiguous",
    "http___educator.journeyforcontrol.pdf": "ambiguous",
}

# provisional population focus by filename
POPULATION = {
    "T1DSelfCareManual.pdf": "type1",
    "Living-Well-eith-Type-2-with-updated-Pyramid-June-2017.pdf": "type2",
    "Type_2 _Non-insulin_Patient_Resource_Book-combined.pdf": "type2",
    "type-2-diabetes-in-adults-management-pdf-1837338615493.pdf": "type2",
    "ICMR_GuidelinesType2diabetes2018_0.pdf": "type2",
    "WHO-UCN-NCD-20.1-eng.pdf": "general",
    "BTN_D1_Diabetes Management guidelines.pdf": "general",
    "Guidelines_for_prevention_and_management_of_Diabetes.pdf": "general",
}

DEFAULT_SOURCE_TYPE = "ambiguous"
DEFAULT_POPULATION = "unspecified"

# population focus implied by the evaluation questions (all 12 concern the
# single adult encounter with ICD-9 250.x codes; guideline questions Q006-Q012
# concern routine adult type-2 care unless stated otherwise).
QUESTION_POPULATION = "type2_or_general"


def label_for(source_filename: str) -> dict:
    """Return provisional {source_type, population, population_mismatch} flags."""
    source_type = SOURCE_TYPE.get(source_filename, DEFAULT_SOURCE_TYPE)
    population = POPULATION.get(source_filename, DEFAULT_POPULATION)
    mismatch = population == "type1"  # corpus questions never concern type 1
    return {
        "source_filename": source_filename,
        "source_type": source_type,
        "population": population,
        "population_mismatch_flag": mismatch,
        "labels_provisional_filename_based": True,
    }


def audit_passages(passages) -> dict:
    """Aggregate report-only flags over a passage list (no filtering)."""
    by_file = {}
    for p in passages:
        fn = p.get("source_filename") or "unknown"
        by_file.setdefault(fn, 0)
        by_file[fn] += 1
    rows = [label_for(fn) for fn in sorted(by_file)]
    mismatched = [r for r in rows if r["population_mismatch_flag"]]
    return {
        "distinct_sources": len(rows),
        "passage_counts_by_source": by_file,
        "labels": rows,
        "type1_sources_present": [
            {"source_filename": r["source_filename"],
             "passages": by_file[r["source_filename"]]}
            for r in mismatched
        ],
        "usage": "report_only_never_used_for_ranking",
        "verification_required": True,
    }


def audit_from_manifest(manifest_path) -> dict:
    """Audit the saved 22-PDF corpus manifest (pdf_corpus_manifest.json)."""
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    sources = manifest.get("sources") or []
    rows = []
    for s in sources:
        fn = s.get("source_filename") or s.get("filename") or "unknown"
        row = label_for(fn)
        row["status"] = s.get("status")
        row["supplemental_passages"] = s.get("supplemental_passage_count")
        rows.append(row)
    mismatched = [r for r in rows if r["population_mismatch_flag"]]
    return {
        "source_count": len(rows),
        "labels": rows,
        "type1_sources_present": [r["source_filename"] for r in mismatched],
        "usage": "report_only_never_used_for_ranking",
        "verification_required": True,
    }
