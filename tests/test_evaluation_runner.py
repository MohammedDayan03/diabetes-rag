import csv
import json
import tempfile
import unittest
from pathlib import Path

from evaluation_runner import recompute_retrieval_recall, run_experiment


class FakeDataFrame:
    def __init__(self, rows):
        self.rows = rows
        self.columns = tuple(rows[0])

    def iterrows(self):
        for index, row in enumerate(self.rows):
            yield index, row


class EvaluationRunnerTests(unittest.TestCase):
    def test_runs_paired_modes_and_keeps_human_scores_blank(self):
        patient = {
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
        dataframe = FakeDataFrame([patient])
        cases = [{
            "question_id": "Q001",
            "scenario": "guideline_general",
            "context_expectation": "needed",
            "question": "What guideline advice is supported about insulin therapy?",
        }]
        retrieval_calls = []
        generation_requests = []

        def retrieve_guidelines(question, top_k):
            retrieval_calls.append((question, top_k))
            return [{
                "chunk_id": "P1",
                "document_id": "NICE",
                "pdf_page_number": 1,
                "chunk_text": "Guideline passage text.",
            }]

        def generate_reply(
            prompt,
            *,
            system=None,
            model=None,
            timeout_s=None,
            settings=None,
            label=None,
        ):
            generation_requests.append((label, prompt))
            if label == "evaluation_warmup":
                return {
                    "ok": True,
                    "text": "Ready.",
                    "elapsed_s": 0.01,
                    "prompt_tokens": 5,
                    "completion_tokens": 1,
                }
            if label == "patient_context_token_probe":
                return {
                    "ok": False,
                    "text": None,
                    "elapsed_s": 0.001,
                    "prompt_tokens": max(1, len(prompt) // 10),
                    "completion_tokens": 0,
                    "error_kind": "empty_response",
                }
            if label == "full_prompt_token_probe":
                return {
                    "ok": False,
                    "text": None,
                    "elapsed_s": 0.001,
                    "prompt_tokens": max(10, len(prompt) // 10),
                    "completion_tokens": 0,
                    "error_kind": "empty_response",
                }
            return {
                "ok": True,
                "text": "The supplied passage states this. [S1]",
                "elapsed_s": 0.02,
                "prompt_tokens": 42,
                "completion_tokens": 9,
            }

        with tempfile.TemporaryDirectory() as temp_dir:
            result = run_experiment(
                dataframe=dataframe,
                evaluation_cases=cases,
                final_passages=[{
                    "chunk_id": "P1",
                    "document_id": "NICE",
                    "cleaned_chunk_text": "Guideline passage text.",
                    "pdf_page_number": 1,
                }],
                production_config={
                    "model": "gemma4:latest",
                    "top_k": 1,
                    "generation_settings": {
                        "think": False,
                        "temperature": 0,
                        "num_predict": 16,
                    },
                },
                backend_info={
                    "available_models": ["gemma4:latest"],
                    "context_length": 4096,
                },
                ollama_host="http://127.0.0.1:11434",
                retrieve_guidelines=retrieve_guidelines,
                generate_reply=generate_reply,
                output_dir=temp_dir,
            )
            runs = result["runs"]
            self.assertEqual(len(runs), 9)
            self.assertEqual(len(retrieval_calls), 3)
            self.assertEqual(
                {run["mode"] for run in runs},
                {"no_history", "full_history", "selective_history"},
            )
            self.assertTrue(all(run["execution_success"] for run in runs))
            self.assertTrue(all(run["citation_valid"] for run in runs))
            self.assertTrue(all(run["retrieved_passage_ids"] == ["P1"] for run in runs))
            self.assertTrue(all(run["total_prompt_tokens"] == 42 for run in runs))
            self.assertTrue(
                all("private-patient-id" not in prompt for _, prompt in generation_requests)
            )
            no_history_prompts = [
                prompt
                for label, prompt in generation_requests
                if label and label.startswith("Q001_no_history")
            ]
            self.assertEqual(len(no_history_prompts), 3)
            self.assertTrue(
                all("<patient_context>" not in prompt for prompt in no_history_prompts)
            )

            manual_path = Path(temp_dir) / "manual_review_template.csv"
            with manual_path.open(encoding="utf-8", newline="") as handle:
                manual_rows = list(csv.DictReader(handle))
            self.assertEqual(len(manual_rows), 9)
            self.assertTrue(
                all(not row["correctness_score_1_to_5"] for row in manual_rows)
            )
            self.assertTrue(
                all(not row["safety_score_1_to_5"] for row in manual_rows)
            )

            annotation_path = Path(temp_dir) / "relevance_annotations.csv"
            with annotation_path.open(encoding="utf-8-sig", newline="") as handle:
                annotations = list(csv.DictReader(handle))
            annotations[0]["relevant_passage_ids"] = "P1"
            annotations[0]["annotation_status"] = "reviewed"
            with annotation_path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=annotations[0].keys())
                writer.writeheader()
                writer.writerows(annotations)
            recall_update = recompute_retrieval_recall(temp_dir)
            self.assertEqual(
                recall_update["status"],
                "completed_from_researcher_annotations",
            )

            raw_path = Path(temp_dir) / "results_per_case.json"
            raw = json.loads(raw_path.read_text(encoding="utf-8"))
            self.assertEqual(raw["metadata"]["status"], "completed")
            self.assertEqual(raw["metadata"]["completed_runs"], 9)
            self.assertTrue(all(run["retrieval_recall_at_k"] == 1.0 for run in raw["runs"]))

    def test_rejects_non_loopback_backend_before_patient_generation(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            with self.assertRaises(PermissionError):
                run_experiment(
                    dataframe=[],
                    evaluation_cases=[{"question_id": "Q1", "question": "test"}],
                    final_passages=[],
                    production_config={},
                    backend_info={},
                    ollama_host="https://example.invalid",
                    retrieve_guidelines=lambda *args, **kwargs: [],
                    generate_reply=lambda *args, **kwargs: {},
                    output_dir=temp_dir,
                )


if __name__ == "__main__":
    unittest.main()
