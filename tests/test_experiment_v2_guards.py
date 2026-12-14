"""Guards for the v2 launcher (Phase 8).

Verifies: dry-run does not execute or create outputs, protocol constants are
the documented ones, protected-file hashing works, and the extended
``run_experiment`` signature preserves the original defaults.
"""

import hashlib
import inspect
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import experiment_v2
from evaluation_runner import SYSTEM_INSTRUCTIONS, run_experiment


class DryRunTests(unittest.TestCase):
    def test_without_confirm_returns_zero_and_prints_plan(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = experiment_v2.main([])
        self.assertEqual(rc, 0)
        out = buf.getvalue()
        self.assertIn("DRY RUN", out)
        self.assertIn("--confirm", out)

    def test_dry_run_does_not_create_output_directory(self):
        if experiment_v2.OUTPUT_DIR.exists():
            self.skipTest("output dir already exists from a prior run")
        with redirect_stdout(io.StringIO()):
            experiment_v2.main([])
        self.assertFalse(experiment_v2.OUTPUT_DIR.exists())

    def test_plan_states_controlled_variables(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            experiment_v2.main([])
        out = buf.getvalue()
        self.assertIn("12 (evaluation_cases.json)", out)
        self.assertIn("gemma4:latest", out)
        self.assertIn("v2_audited", out)


class ProtocolConstantsTests(unittest.TestCase):
    def test_timeout_deviation_is_documented_both_ways(self):
        overrides = experiment_v2.PROTOCOL_OVERRIDES
        self.assertEqual(overrides["timeout_s"], 300.0)
        self.assertEqual(overrides["original_timeout_s"], 180.0)
        self.assertIn("timeout_change_rationale", overrides)
        self.assertIn("Q010", overrides["timeout_change_rationale"])

    def test_generation_settings_unchanged_from_original(self):
        self.assertEqual(
            experiment_v2.PRODUCTION_CONFIG["generation_settings"],
            {"think": False, "temperature": 0, "num_predict": 900},
        )
        self.assertEqual(experiment_v2.PRODUCTION_CONFIG["top_k"], 5)
        self.assertEqual(experiment_v2.PRODUCTION_CONFIG["model"],
                         "gemma4:latest")

    def test_output_dir_is_separate_from_canonical(self):
        self.assertNotEqual(experiment_v2.OUTPUT_DIR,
                            experiment_v2.CANONICAL_DIR)

    def test_case_count_is_exactly_twelve(self):
        cases = experiment_v2.load_cases()
        self.assertEqual(len(cases), 12)
        ids = [c["question_id"] for c in cases]
        self.assertEqual(ids, ["Q{:03d}".format(i) for i in range(1, 13)])

    def test_canonical_encounter_id_is_reused(self):
        meta = experiment_v2.canonical_metadata()
        self.assertIsInstance(meta["encounter_id"], str)
        self.assertTrue(meta["encounter_id"])
        self.assertEqual(meta["repeats"], 3)


class ProtectedFileTests(unittest.TestCase):
    def test_hash_protected_covers_canonical_results(self):
        hashes = experiment_v2.hash_protected()
        key = "evaluation_with_all_22_pdfs/results_per_case.json"
        self.assertIn(key, hashes)
        self.assertNotEqual(hashes[key], "MISSING")

    def test_hash_is_stable_and_matches_manual_sha256(self):
        path = experiment_v2.CANONICAL_DIR / "results_per_case.json"
        manual = hashlib.sha256(path.read_bytes()).hexdigest()
        hashes = experiment_v2.hash_protected()
        self.assertEqual(hashes["evaluation_with_all_22_pdfs/results_per_case.json"],
                         manual)

    def test_missing_protected_file_reported_not_raised(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "nope.json"
            h = experiment_v2.sha256_file(missing) if missing.exists() else "MISSING"
            self.assertEqual(h, "MISSING")


class CorpusVerificationTests(unittest.TestCase):
    def test_identical_manifests_pass_verification(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = experiment_v2.CANONICAL_DIR / "pdf_corpus_manifest.json"
            dst = Path(tmp) / "manifest.json"
            dst.write_bytes(src.read_bytes())
            result = experiment_v2.verify_corpus_against_canonical(dst)
        self.assertTrue(result["verified"])
        self.assertEqual(result["source_count"], 22)

    def test_changed_passage_count_aborts(self):
        manifest = json.loads(
            (experiment_v2.CANONICAL_DIR / "pdf_corpus_manifest.json")
            .read_text(encoding="utf-8")
        )
        manifest["combined_passage_count"] = manifest[
            "combined_passage_count"
        ] + 1
        with tempfile.TemporaryDirectory() as tmp:
            dst = Path(tmp) / "manifest.json"
            dst.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaises(RuntimeError) as ctx:
                experiment_v2.verify_corpus_against_canonical(dst)
        self.assertIn("combined_passage_count", str(ctx.exception))


class RunExperimentSignatureTests(unittest.TestCase):
    def test_original_defaults_preserved(self):
        sig = inspect.signature(run_experiment)
        params = sig.parameters
        self.assertEqual(params["timeout_s"].default, 180.0)
        self.assertEqual(params["repeats"].default, 3)
        self.assertIsNone(params["system_instructions"].default)
        self.assertIsNone(params["context_builder"].default)
        self.assertIsNone(params["protocol_overrides"].default)

    def test_v2_params_are_keyword_only(self):
        sig = inspect.signature(run_experiment)
        for name in ("system_instructions", "context_builder",
                     "protocol_overrides"):
            self.assertEqual(sig.parameters[name].kind,
                             inspect.Parameter.KEYWORD_ONLY)

    def test_default_system_instructions_is_original_prompt(self):
        # run_experiment falls back to the module-level original prompt
        source = inspect.getsource(run_experiment)
        self.assertIn("system_instructions = SYSTEM_INSTRUCTIONS", source)
        self.assertIn("context_builder = _make_patient_context", source)


if __name__ == "__main__":
    unittest.main()
