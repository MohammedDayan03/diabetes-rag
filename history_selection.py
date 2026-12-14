"""Selective patient-history field selection, version 2.

The original selector (``evaluation_runner.select_fields``, method label
``rule_based_keyword_to_field_group``) is preserved unchanged in
``evaluation_runner.py`` and remains reconstructible. This module provides an
*opt-in* v2 used only by the new experiment.

What v2 fixes (docs/technical_audit.md, Phase 3)
------------------------------------------------
1. **Temporal questions injected irrelevant fields.** Q009 ("On what calendar
   date did this hospital stay occur, and when was the previous admission?")
   matched the *utilization* group through "hospital stay"/"admission", so the
   record was padded with ``time_in_hospital``, ``num_lab_procedures`` ...
   even though the pilot encounter dataset contains **no date field at all**
   (evaluation_runner.DATASET_LIMITATIONS). v2 detects temporal intent first
   and selects *no* fields, with an explicit rationale stating that temporal
   information is absent from the record — the model must then acknowledge the
   missing information instead of receiving distractor fields.
2. **Matched-but-absent groups are surfaced.** If a matched field group has no
   columns present in the supplied record, v2 appends an explicit note to the
   rationale instead of silently selecting nothing from it.

Invariants kept from v1 (and tested in tests/test_history_selection.py):
* three modes only: ``no_history`` / ``full_history`` / ``selective_history``;
* only fields that physically exist in the record can be selected (nothing is
  invented; ``excluded_fields`` are still never selected);
* values are rendered verbatim downstream by
  ``evaluation_runner._make_patient_context`` (wording/units preserved);
* the selected field list and the resulting context token count are recorded
  per run by the experiment runner.
"""

from __future__ import annotations

import json

from evaluation_runner import (
    DATASET_LIMITATIONS,
    EXCLUDED_FIELDS,
    QUESTION_TERMS,
    _ELIGIBLE_FIELDS,
    _FIELD_TO_GROUP,
    _MODES,
    _contains_term,
    _value_status,
    select_fields,
)

SELECTOR_VERSION = "v2_keyword_to_field_group_with_temporal_guard"

# Signals indicating the question asks for temporal information. The pilot
# encounter record has no date/chronology fields, so a temporal question can
# never be answered from it (see DATASET_LIMITATIONS).
TEMPORAL_TERMS = (
    "date",
    "calendar",
    "when",
    "chronology",
    "timeline",
    "previous admission",
    "day of",
    "month",
    "year",
)


def _is_temporal(question: str) -> bool:
    return any(_contains_term(question, term) for term in TEMPORAL_TERMS)


def _matched_groups(question: str) -> tuple:
    """Field groups whose question terms match, in stable definition order."""
    return tuple(
        group
        for group, terms in QUESTION_TERMS.items()
        if any(_contains_term(question, term) for term in terms)
    )


def select_fields_v2(question: str, available_columns, mode: str) -> dict:
    """v2 selector. Same core return shape as ``select_fields`` plus version.

    For ``no_history`` and ``full_history`` v2 is behaviourally identical to
    v1 (the mode itself determines the selection); the version tag is added so
    every run records which selector produced it.
    """
    if mode not in _MODES:
        raise ValueError("Unsupported evaluation mode: " + str(mode))

    if mode != "selective_history":
        result = select_fields(question, available_columns, mode)
        result["selector_version"] = SELECTOR_VERSION
        return result

    available = set(available_columns)
    eligible = tuple(f for f in _ELIGIBLE_FIELDS if f in available)
    excluded = tuple(f for f in EXCLUDED_FIELDS if f in available)

    if _is_temporal(question):
        # No date/chronology fields exist in this record: select nothing and
        # say why, rather than padding the context with distractor fields.
        matched = _matched_groups(question)
        rationale = (
            "Temporal/date question detected; the encounter record contains "
            "no date or chronology fields, so no patient fields were selected.",
        )
        if matched:
            rationale = rationale + (
                "Non-temporal signal(s) also matched but were suppressed: "
                + ", ".join(matched)
                + ".",
            )
        return {
            "selected_fields": (),
            "omitted_fields": eligible,
            "excluded_fields": excluded,
            "selection_rationale": rationale,
            "selector_version": SELECTOR_VERSION,
        }

    matched = _matched_groups(question)
    selected = tuple(f for f in eligible if _FIELD_TO_GROUP[f] in matched)

    if matched:
        rationale = tuple(
            "Question terms matched the " + g + " field group."
            for g in matched
        )
        unavailable = tuple(
            g for g in matched
            if not any(_FIELD_TO_GROUP[f] == g for f in eligible)
        )
        if unavailable:
            rationale = rationale + (
                "Matched group(s) with no fields present in this record: "
                + ", ".join(unavailable)
                + ".",
            )
    else:
        rationale = (
            "No patient-history field group is relevant to this question; no "
            "patient fields selected.",
        )

    return {
        "selected_fields": selected,
        "omitted_fields": tuple(f for f in eligible if f not in set(selected)),
        "excluded_fields": excluded,
        "selection_rationale": rationale,
        "selector_version": SELECTOR_VERSION,
    }


def make_patient_context_v2(row, question, mode, available_columns):
    """Render the patient-context block using the v2 selector.

    Byte-compatible with ``evaluation_runner._make_patient_context`` for the
    same selection: same JSON envelope (``scope``, ``limitations``,
    ``field_values``), same ``_value_status`` rendering of each value (so
    wording and units are preserved verbatim), same empty string for
    ``no_history``. Returns ``(selection, values, rendered)`` where
    ``selection`` additionally carries ``selector_version``.
    """
    selection = select_fields_v2(question, available_columns, mode)
    if mode == "no_history":
        return selection, {}, ""
    values = {
        field: _value_status(row.get(field))
        for field in selection["selected_fields"]
    }
    rendered = json.dumps(
        {
            "scope": "single_encounter",
            "limitations": list(DATASET_LIMITATIONS),
            "field_values": values,
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    return selection, values, rendered
