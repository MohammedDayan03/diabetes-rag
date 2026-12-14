"""End-to-end (offline) test of the v2 experiment wiring.

Runs ``run_experiment`` with the v2 opt-in parameters using fake retrieval and
generation functions — no backend, no model, no experiment output. Verifies:
* v2 prompt actually reaches the generator;
* v2 selector version is recorded per run;
* protocol overrides land in metadata;
* the legacy call path (no v2 params) is unchanged;
* the output-directory overwrite guard holds.
"""

import json
import tempfile
import unittest
from pathlib import Path

from evaluation_runner import SYSTEM_INSTRUCTIONS, run_experiment
from history_selection import SELECTOR_VERSION, make_patient_context_v2
from prompting import SYSTEM_INSTRUCTIONS_V2

PATIENT = {
    "encounter_id": "enc-1",
    "patient_nbr": "private-patient-id",
    "age": "[40-50)",
    "gender": "Female",
    "race": "Caucasian",
    "diag_1": "250.00",
    "diag_2": "?",
    "diag_3": "?",
    "number_diagnoses": "2",
    "insulin": "Down",
    "metformin": "No",
    "diabetesMed": "Yes",
    "A1Cresult": "None",
    "max_glu_serum": "None",
    "time_in_hospital": "3",
    "num_lab_procedures": "20",
    "num_procedures": "0",
    "number_outpatient": "0",
    "number_emergency": "0",
    "number_inpatient": "0",
}


class FakeDataFrame:
    def __init__(self, rows):
        self.rows = rows
        self.columns = tuple(rows[0])

    def iterrows(self):
        for index, row in enumerate(self.rows):
            yield index, row


CASES = [{
    "question_id": "Q001",
    "scenario": "patient_facts",
    "context_expectation": "needed",
    "question": "What exact HbA1c percentage was measured in this encounter?",
}]

PRODUCTION_CONFIG = {
    "model": "gemma4:latest",
    "top_k": 1,
    "generation_settings": {"think": False, "temperature": 0, "num_predict": 16},
}

BACKEND_INFO = {"available_models": ["gemma4:latest"], "context_length": 4096}


def make_retriever():
    def retrieve_guidelines(question, top_k):
        return [{
            "chunk_id": "P1",
            "document_id": "NICE",
            "pdf_page_number": 1,
            "chunk_text": "A1Cresult categories are recorded as None.",
        }]
    return retrieve_guidelines


def make_generator(capture):
    def generate_reply(prompt, *, system=None, model=None, timeout_s=None,
                       settings=None, label=None):
        capture.append({"label": label, "prompt": prompt, "system": system})
        if label == "evaluation_warmup":
            return {"ok": True, "text": "Ready.", "elapsed_s": 0.01,
                    "prompt_tokens": 5, "completion_tokens": 1}
        if label and label.endswith("_probe") or "probe" in (label or ""):
            return {"ok": False, "text": None, "elapsed_s": 0.001,
                    "prompt_tokens": 10, "completion_tokens": 0,
                    "error_kind": "empty_response"}
        return {"ok": True, "text": "Recorded: None. [S1]", "elapsed_s": 0.02,
                "prompt_tokens": 42, "completion_tokens": 9}
    return generate_reply


class V2WiringTests(unittest.TestCase):
    def _run(self, tmp, **kwargs):
        capture = []
        return run_experiment(
            dataframe=FakeDataFrame([PATIENT]),
            evaluation_cases=CASES,
            final_passages=[{
                "chunk_id": "P1", "document_id": "NICE",
                "cleaned_chunk_text": "A1Cresult categories are recorded as None.",
                "pdf_page_number": 1,
            }],
            production_config=PRODUCTION_CONFIG,
            backend_info=BACKEND_INFO,
            ollama_host="http://127.0.0.1:11434",
            retrieve_guidelines=make_retriever(),
            generate_reply=make_generator(capture),
            output_dir=tmp,
            **kwargs,
        ), capture

    def test_v2_prompt_reaches_generator_and_is_recorded(self):
        with tempfile.TemporaryDirectory() as tmp:
            result, capture = self._run(
                tmp,
                system_instructions=SYSTEM_INSTRUCTIONS_V2,
                context_builder=make_patient_context_v2,
                timeout_s=300.0,
                protocol_overrides={"experiment_version": "v2_audited",
                                    "timeout_s": 300.0},
            )
            gen_calls = [c for c in capture
                         if c["label"] and c["label"].startswith("Q001_")]
            self.assertTrue(gen_calls)
            for call in gen_calls:
                self.assertIn("patient_context", call["system"])
                self.assertNotEqual(call["system"], SYSTEM_INSTRUCTIONS)
            self.assertEqual(
                result["metadata"]["protocol_overrides"]["timeout_s"], 300.0
            )
            for run in result["runs"]:
                self.assertEqual(run["selector_version"], SELECTOR_VERSION)
            raw = json.loads(
                Path(tmp, "results_per_case.json").read_text(encoding="utf-8")
            )
            self.assertEqual(raw["metadata"]["protocol_overrides"]
                             ["experiment_version"], "v2_audited")

    def test_legacy_path_unchanged_without_v2_params(self):
        with tempfile.TemporaryDirectory() as tmp:
            result, capture = self._run(tmp)
            self.assertNotIn("protocol_overrides", result["metadata"])
            gen_calls = [c for c in capture
                         if c["label"] and c["label"].startswith("Q001_")]
            for call in gen_calls:
                self.assertEqual(call["system"], SYSTEM_INSTRUCTIONS)
            for run in result["runs"]:
                self.assertEqual(
                    run["selector_version"],
                    "v1_rule_based_keyword_to_field_group",
                )

    def test_v2_selector_changes_selected_fields_for_temporal_style_q(self):
        # the case question asks for a measured value -> lab group under v2
        with tempfile.TemporaryDirectory() as tmp:
            result, _ = self._run(
                tmp,
                context_builder=make_patient_context_v2,
                system_instructions=SYSTEM_INSTRUCTIONS_V2,
            )
            sel = next(r for r in result["runs"]
                       if r["mode"] == "selective_history")
            self.assertIn("A1Cresult", sel["selected_fields"])

    def test_overwrite_guard_refuses_existing_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._run(tmp)
            with self.assertRaises(FileExistsError):
                self._run(tmp)

    def test_prompt_characters_reflect_v2_prompt_length(self):
        with tempfile.TemporaryDirectory() as tmp:
            result, _ = self._run(
                tmp, system_instructions=SYSTEM_INSTRUCTIONS_V2,
                context_builder=make_patient_context_v2,
            )
            expected = len(SYSTEM_INSTRUCTIONS_V2)
            for run in result["runs"]:
                self.assertGreaterEqual(run["prompt_characters"], expected)


if __name__ == "__main__":
    unittest.main()
