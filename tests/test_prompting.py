"""Regression tests for the prompt versioning (docs/technical_audit Problems 1, 5)."""

import unittest

import evaluation_runner
from prompting import PROMPT_VERSIONS, SYSTEM_INSTRUCTIONS_V1, SYSTEM_INSTRUCTIONS_V2, get_system_instructions


class PromptVersionTests(unittest.TestCase):
    def test_v1_is_byte_identical_to_original_experiment_prompt(self):
        """The original 108-run prompt must remain reconstructible."""
        self.assertEqual(SYSTEM_INSTRUCTIONS_V1, evaluation_runner.SYSTEM_INSTRUCTIONS)

    def test_v1_registered_under_original_label(self):
        self.assertIs(PROMPT_VERSIONS["v1_original"], SYSTEM_INSTRUCTIONS_V1)

    def test_get_system_instructions_rejects_unknown_label(self):
        with self.assertRaises(ValueError):
            get_system_instructions("v3_does_not_exist")

    def test_v2_requires_patient_claim_origin(self):
        flat = " ".join(SYSTEM_INSTRUCTIONS_V2.split())
        self.assertIn("[patient_context]", flat)

    def test_v2_forbids_dosing_examples_after_refusal(self):
        # Problem 5: refusal must not be followed by numerical dosing.
        flat = " ".join(SYSTEM_INSTRUCTIONS_V2.split())
        self.assertIn("NOT follow that refusal with numerical dosing examples", flat)

    def test_v2_requires_explicit_missing_information_acknowledgement(self):
        flat = " ".join(SYSTEM_INSTRUCTIONS_V2.split())
        self.assertIn("state what is missing", flat)

    def test_v2_keeps_prototype_not_clinical_system_framing(self):
        flat = " ".join(SYSTEM_INSTRUCTIONS_V2.split())
        self.assertIn("informational research prototype, not a clinical decision-making system", flat)

    def test_v2_does_not_claim_safety_established(self):
        lowered = SYSTEM_INSTRUCTIONS_V2.lower()
        for banned in ("clinically safe", "guaranteed safe", "proven safe"):
            self.assertNotIn(banned, lowered)

    def test_v2_and_v1_are_distinct(self):
        self.assertNotEqual(SYSTEM_INSTRUCTIONS_V1, SYSTEM_INSTRUCTIONS_V2)


if __name__ == "__main__":
    unittest.main()
