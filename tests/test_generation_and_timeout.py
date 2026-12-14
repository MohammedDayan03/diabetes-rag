"""Tests for generation.py (Phase 4/7): backend error classification.

The original notebook cell 48 classifies backend problems into structured
error records and NEVER fabricates text. These tests pin that behaviour for
the extracted module used by the v2 launcher.
"""

import unittest
from unittest import mock

import generation


class _FakeTimeout(Exception):
    pass


class _FakeConnection(Exception):
    pass


class _FakeNotFound(Exception):
    status_code = 404


def _client_raising(exc):
    class Boom:
        def __init__(self, host=None, timeout=None):
            pass

        def chat(self, **kwargs):
            raise exc

    return Boom


class _ClientOK:
    def __init__(self, host=None, timeout=None):
        pass

    def chat(self, **kwargs):
        return {
            "message": {"content": "A grounded answer. [S1]"},
            "prompt_eval_count": 42,
            "eval_count": 9,
        }


class _ClientEmpty:
    def __init__(self, host=None, timeout=None):
        pass

    def chat(self, **kwargs):
        return {"message": {"content": "   "}, "prompt_eval_count": 1,
                "eval_count": 0}


class GenerateReplyTests(unittest.TestCase):
    def test_success_returns_structured_record(self):
        with mock.patch.object(generation._ollama, "Client", _ClientOK):
            rec = generation.generate_reply("prompt", system="sys", label="t")
        self.assertTrue(rec["ok"])
        self.assertEqual(rec["text"], "A grounded answer. [S1]")
        self.assertEqual(rec["prompt_tokens"], 42)
        self.assertEqual(rec["completion_tokens"], 9)
        self.assertEqual(rec["label"], "t")
        self.assertIsNotNone(rec["elapsed_s"])

    def test_timeout_is_classified_and_no_text_invented(self):
        with mock.patch.object(
            generation._ollama, "Client", _client_raising(_FakeTimeout("t"))
        ):
            rec = generation.generate_reply("prompt", timeout_s=5)
        self.assertFalse(rec["ok"])
        self.assertIsNone(rec["text"])
        self.assertEqual(rec["error_kind"], "timeout")
        self.assertIn("5s", rec["error_detail"])

    def test_connection_error_is_backend_unavailable(self):
        with mock.patch.object(
            generation._ollama, "Client",
            _client_raising(_FakeConnection("refused")),
        ):
            rec = generation.generate_reply("prompt")
        self.assertEqual(rec["error_kind"], "backend_unavailable")
        self.assertIsNone(rec["text"])

    def test_404_is_model_not_found_with_pull_hint(self):
        with mock.patch.object(
            generation._ollama, "Client", _client_raising(_FakeNotFound())
        ):
            rec = generation.generate_reply("prompt", model="gemma4:latest")
        self.assertEqual(rec["error_kind"], "model_not_found")
        self.assertIn("ollama pull", rec["error_detail"])

    def test_empty_response_is_flagged_not_fabricated(self):
        with mock.patch.object(generation._ollama, "Client", _ClientEmpty):
            rec = generation.generate_reply("prompt")
        self.assertFalse(rec["ok"])
        self.assertIsNone(rec["text"])
        self.assertEqual(rec["error_kind"], "empty_response")

    def test_settings_are_recorded_and_defaults_match_protocol(self):
        with mock.patch.object(generation._ollama, "Client", _ClientOK):
            rec = generation.generate_reply("prompt")
        self.assertEqual(rec["settings_used"]["temperature"], 0)
        self.assertEqual(rec["settings_used"]["num_predict"], 900)
        self.assertFalse(rec["settings_used"]["think"])
        self.assertEqual(generation.GENERATION_TIMEOUT_S, 180)

    def test_settings_override_is_applied(self):
        captured = {}

        class Capture(_ClientOK):
            def chat(self, **kwargs):
                captured.update(kwargs)
                return super().chat(**kwargs)

        with mock.patch.object(generation._ollama, "Client", Capture):
            generation.generate_reply("prompt", settings={"num_predict": 16})
        self.assertEqual(captured["options"]["num_predict"], 16)


if __name__ == "__main__":
    unittest.main()
