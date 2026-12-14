"""Tests for selective-history selection v2 (Phase 3).

Covers: temporal questions, multi-field questions, questions with no relevant
information, exclusion rules, and context rendering (values verbatim, only
selected fields, token-relevant fields recorded).
"""

import json
import unittest

from evaluation_runner import (
    DATASET_LIMITATIONS,
    EXCLUDED_FIELDS,
    _ELIGIBLE_FIELDS,
    select_fields,
)
from history_selection import (
    SELECTOR_VERSION,
    make_patient_context_v2,
    select_fields_v2,
)

# Available columns = every eligible field plus every excluded field, so the
# tests exercise both selection and exclusion paths.
AVAILABLE_COLUMNS = tuple(_ELIGIBLE_FIELDS) + tuple(EXCLUDED_FIELDS)

Q_TEMPORAL = ("On what calendar date did this hospital stay occur, "
              "and when was the previous admission?")
Q_LABS = "What exact HbA1c percentage was measured in this encounter?"
Q_MEDS = ("Which diabetes medication status categories, including insulin "
          "and metformin, are recorded?")
Q_GUIDELINE = ("What is NICE's general position on routine finger-prick "
               "testing for adults with type 2 diabetes?")

# A minimal encounter row (string values, as read from the pilot CSV).
ROW = {field: "value_" + field for field in AVAILABLE_COLUMNS}
ROW.update({
    "encounter_id": "enc-1",
    "A1Cresult": ">7",
    "max_glu_serum": "Norm",
    "insulin": "Steady",
    "metformin": "No",
    "time_in_hospital": "3",
})


class TemporalQuestionTests(unittest.TestCase):
    def test_temporal_question_selects_no_fields_v2(self):
        result = select_fields_v2(Q_TEMPORAL, AVAILABLE_COLUMNS, "selective_history")
        self.assertEqual(result["selected_fields"], ())

    def test_temporal_rationale_states_record_has_no_dates(self):
        result = select_fields_v2(Q_TEMPORAL, AVAILABLE_COLUMNS, "selective_history")
        joined = " ".join(result["selection_rationale"])
        self.assertIn("no date or chronology fields", joined)

    def test_temporal_guard_surfaces_suppressed_non_temporal_match(self):
        # "hospital stay" still matches the utilization group; v2 must say so
        # instead of silently dropping it (no silent drops).
        result = select_fields_v2(Q_TEMPORAL, AVAILABLE_COLUMNS, "selective_history")
        joined = " ".join(result["selection_rationale"])
        self.assertIn("suppressed", joined)

    def test_v1_still_pads_temporal_question_with_utilization_fields(self):
        """Documents the original behaviour that v2 fixes (regression pin)."""
        v1 = select_fields(Q_TEMPORAL, AVAILABLE_COLUMNS, "selective_history")
        self.assertIn("time_in_hospital", v1["selected_fields"])


class MultiFieldAndEmptySelectionTests(unittest.TestCase):
    def test_lab_question_selects_lab_group(self):
        result = select_fields_v2(Q_LABS, AVAILABLE_COLUMNS, "selective_history")
        self.assertIn("A1Cresult", result["selected_fields"])
        self.assertIn("max_glu_serum", result["selected_fields"])

    def test_medication_question_selects_medication_fields(self):
        result = select_fields_v2(Q_MEDS, AVAILABLE_COLUMNS, "selective_history")
        self.assertIn("insulin", result["selected_fields"])
        self.assertIn("metformin", result["selected_fields"])

    def test_guideline_question_with_no_matching_group_selects_nothing(self):
        result = select_fields_v2(Q_GUIDELINE, AVAILABLE_COLUMNS, "selective_history")
        self.assertEqual(result["selected_fields"], ())
        joined = " ".join(result["selection_rationale"])
        self.assertIn("no patient fields selected", joined.lower())

    def test_matched_group_absent_from_record_is_reported(self):
        cols = tuple(f for f in AVAILABLE_COLUMNS if f != "A1Cresult"
                     and f != "max_glu_serum")
        result = select_fields_v2(Q_LABS, cols, "selective_history")
        joined = " ".join(result["selection_rationale"])
        self.assertIn("no fields present in this record", joined)


class ModeInvariantTests(unittest.TestCase):
    def test_only_three_modes_accepted(self):
        with self.assertRaises(ValueError):
            select_fields_v2(Q_LABS, AVAILABLE_COLUMNS, "half_history")

    def test_no_history_selects_nothing(self):
        result = select_fields_v2(Q_MEDS, AVAILABLE_COLUMNS, "no_history")
        self.assertEqual(result["selected_fields"], ())

    def test_full_history_selects_all_eligible(self):
        result = select_fields_v2(Q_MEDS, AVAILABLE_COLUMNS, "full_history")
        self.assertEqual(
            set(result["selected_fields"]),
            {f for f in _ELIGIBLE_FIELDS if f in AVAILABLE_COLUMNS},
        )

    def test_excluded_fields_never_selected_in_any_mode(self):
        for mode in ("no_history", "full_history", "selective_history"):
            for question in (Q_TEMPORAL, Q_LABS, Q_MEDS, Q_GUIDELINE):
                result = select_fields_v2(question, AVAILABLE_COLUMNS, mode)
                self.assertEqual(
                    set(result["selected_fields"]) & set(EXCLUDED_FIELDS), set()
                )

    def test_every_mode_records_selector_version(self):
        for mode in ("no_history", "full_history", "selective_history"):
            result = select_fields_v2(Q_LABS, AVAILABLE_COLUMNS, mode)
            self.assertEqual(result["selector_version"], SELECTOR_VERSION)


class ContextRenderingTests(unittest.TestCase):
    def test_no_history_renders_empty_context(self):
        _, values, rendered = make_patient_context_v2(
            ROW, Q_MEDS, "no_history", AVAILABLE_COLUMNS
        )
        self.assertEqual(values, {})
        self.assertEqual(rendered, "")

    def test_selective_context_contains_only_selected_fields(self):
        selection, values, rendered = make_patient_context_v2(
            ROW, Q_LABS, "selective_history", AVAILABLE_COLUMNS
        )
        parsed = json.loads(rendered)
        self.assertEqual(
            set(parsed["field_values"]), set(selection["selected_fields"])
        )
        self.assertIn("A1Cresult", parsed["field_values"])

    def test_values_are_rendered_verbatim_with_dataset_limitations(self):
        _, _, rendered = make_patient_context_v2(
            ROW, Q_LABS, "selective_history", AVAILABLE_COLUMNS
        )
        parsed = json.loads(rendered)
        self.assertEqual(parsed["scope"], "single_encounter")
        self.assertEqual(parsed["limitations"], list(DATASET_LIMITATIONS))
        # verbatim value rendering (same _value_status path as v1)
        self.assertEqual(parsed["field_values"]["A1Cresult"]["value"], ">7")

    def test_context_never_contains_fields_absent_from_record(self):
        cols = tuple(f for f in AVAILABLE_COLUMNS if f != "A1Cresult")
        _, _, rendered = make_patient_context_v2(
            ROW, Q_LABS, "selective_history", cols
        )
        parsed = json.loads(rendered)
        # field_values must only contain fields physically in the record
        # (the dataset-limitations text may still mention field names)
        self.assertNotIn("A1Cresult", parsed["field_values"])

    def test_context_is_json_and_roundtrips(self):
        _, _, rendered = make_patient_context_v2(
            ROW, Q_MEDS, "selective_history", AVAILABLE_COLUMNS
        )
        json.loads(rendered)  # must not raise

    def test_full_context_bigger_than_selective_for_same_question(self):
        _, _, full = make_patient_context_v2(
            ROW, Q_LABS, "full_history", AVAILABLE_COLUMNS
        )
        _, _, sel = make_patient_context_v2(
            ROW, Q_LABS, "selective_history", AVAILABLE_COLUMNS
        )
        self.assertGreater(len(full), len(sel))


if __name__ == "__main__":
    unittest.main()
