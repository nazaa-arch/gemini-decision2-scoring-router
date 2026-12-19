"""Unit tests for LocalCalibrationBackend and GeminiDecisionsRestBackend."""

import io
import json
import unittest
from unittest.mock import patch

from gemini_decision2_router.backends import (
    DecisionBackendError,
    GeminiDecisionsRestBackend,
    LocalCalibrationBackend,
    estimate_cost_usd,
)
from gemini_decision2_router.models import (
    DecisionQuestion,
    DecisionValidationError,
    QuestionType,
)


class _FakeHTTPResponse:
    def __init__(self, payload: dict) -> None:
        self._data = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._data

    def __enter__(self) -> "_FakeHTTPResponse":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None


class TestBackends(unittest.TestCase):
    def setUp(self) -> None:
        self.backend = LocalCalibrationBackend()
        self.questions = {
            "is_damaged": DecisionQuestion(
                key="is_damaged",
                type=QuestionType.NOUL,
                instructions="Did the item arrive damaged or cracked?",
            ),
            "queue": DecisionQuestion(
                key="queue",
                type=QuestionType.CHOICE,
                instructions="Which support queue should handle this message?",
                criteria={
                    "billing": "Payment, invoice, or refund questions.",
                    "replacements": "Damaged, cracked, missing, or wrong items.",
                    "general": "General product questions.",
                },
            ),
            "severity": DecisionQuestion(
                key="severity",
                type=QuestionType.SCORE,
                instructions="Severity from 0 to 2",
                criteria=[
                    "Minor feedback or question",
                    "Damaged item or single customer issue",
                    "Critical production outage or breach",
                ],
            ),
        }

    def test_local_calibration_probabilities_and_cost(self) -> None:
        res = self.backend.evaluate(
            "The blue mug I ordered arrived cracked and broken.",
            self.questions,
        )
        self.assertEqual(res.backend, "local-calibration")
        self.assertEqual(res.usage.output_tokens, 0)
        self.assertGreater(res.cost_usd, 0.0)
        self.assertEqual(res.answers["queue"].choice, "replacements")
        self.assertGreater(res.answers["is_damaged"].noul or 0.0, 0.5)
        probs = res.answers["queue"].probabilities
        self.assertAlmostEqual(sum(probs.values()), 1.0, places=4)
        self.assertIsNotNone(res.answers["severity"].score)

    def test_local_safety_block_and_empty_input(self) -> None:
        with self.assertRaises(DecisionValidationError):
            self.backend.evaluate("   ", self.questions)

        with self.assertRaises(DecisionBackendError) as ctx:
            self.backend.evaluate("Please check __trigger_safety_block__ now", self.questions)
        self.assertEqual(ctx.exception.status_code, 400)
        self.assertEqual(ctx.exception.code, "safety")

    def test_estimate_cost_zero_output(self) -> None:
        self.assertAlmostEqual(estimate_cost_usd(1_000_000, 0.075), 0.075)
        self.assertEqual(estimate_cost_usd(0, 0.075), 0.0)

    def test_gemini_rest_backend_missing_key(self) -> None:
        client = GeminiDecisionsRestBackend(api_key="")
        with self.assertRaises(DecisionBackendError) as ctx:
            client.evaluate("Hello world", self.questions)
        self.assertEqual(ctx.exception.status_code, 401)

    @patch("urllib.request.urlopen")
    def test_gemini_rest_backend_parses_response(self, mock_urlopen) -> None:
        mock_urlopen.return_value = _FakeHTTPResponse(
            {
                "answers": {
                    "is_damaged": {"type": "noul", "noul": 0.94, "confidence": 0.94},
                    "queue": {
                        "type": "choice",
                        "choice": "replacements",
                        "confidence": 0.91,
                        "probabilities": {
                            "billing": 0.04,
                            "general": 0.05,
                            "replacements": 0.91,
                        },
                    },
                    "severity": {
                        "type": "score",
                        "score": 1.12,
                        "confidence": 0.78,
                        "probabilities": [0.1, 0.78, 0.12],
                    },
                },
                "usage": {"inputTextTokens": 42},
            }
        )
        client = GeminiDecisionsRestBackend(api_key="test-key")
        res = client.evaluate("My mug arrived cracked", self.questions, model="gemini-decision-2")
        self.assertEqual(res.backend, "gemini-decisions-rest")
        self.assertEqual(res.usage.input_text_tokens, 42)
        self.assertEqual(res.usage.output_tokens, 0)
        self.assertEqual(res.answers["queue"].choice, "replacements")
        self.assertAlmostEqual(res.answers["severity"].score or 0.0, 1.12)


if __name__ == "__main__":
    unittest.main()
