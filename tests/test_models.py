"""Unit tests for data models, validation, and rule matching."""

import unittest

from gemini_decision2_router.models import (
    DecisionAnswer,
    DecisionQuestion,
    DecisionValidationError,
    QuestionType,
    RouteRule,
    UsageStats,
)


class TestModels(unittest.TestCase):
    def test_valid_question_types_serialize(self) -> None:
        noul = DecisionQuestion(key="is_urgent", type=QuestionType.NOUL, instructions="Is it urgent?")
        choice = DecisionQuestion(
            key="queue",
            type=QuestionType.CHOICE,
            instructions="Select queue",
            criteria={"billing": "Invoices", "general": "Other"},
        )
        score = DecisionQuestion(
            key="sev",
            type=QuestionType.SCORE,
            instructions="Rate severity",
            criteria=["Low", "Medium", "High"],
        )

        self.assertEqual(noul.to_api_dict()["type"], "noul")
        self.assertNotIn("criteria", noul.to_api_dict())
        self.assertEqual(choice.to_api_dict()["criteria"]["billing"], "Invoices")
        self.assertEqual(len(score.to_api_dict()["criteria"]), 3)

    def test_invalid_question_specs_raise(self) -> None:
        with self.assertRaises(DecisionValidationError):
            DecisionQuestion(key="bad key!", type=QuestionType.NOUL, instructions="Valid?")

        with self.assertRaises(DecisionValidationError):
            DecisionQuestion(
                key="bad_noul",
                type=QuestionType.NOUL,
                instructions="Has criteria?",
                criteria={"a": "b"},
            )

        with self.assertRaises(DecisionValidationError):
            DecisionQuestion(
                key="too_few_choices",
                type=QuestionType.CHOICE,
                instructions="Only one option",
                criteria={"only": "One"},
            )

        with self.assertRaises(DecisionValidationError):
            DecisionQuestion(
                key="too_few_scores",
                type=QuestionType.SCORE,
                instructions="Only one level",
                criteria=["Single"],
            )

    def test_route_rule_matching_and_thresholds(self) -> None:
        answers = {
            "queue": DecisionAnswer(
                key="queue",
                type=QuestionType.CHOICE,
                confidence=0.82,
                choice="billing",
                probabilities={"billing": 0.82, "general": 0.18},
            ),
            "is_urgent": DecisionAnswer(
                key="is_urgent",
                type=QuestionType.NOUL,
                confidence=0.71,
                noul=0.71,
            ),
            "sev": DecisionAnswer(
                key="sev",
                type=QuestionType.SCORE,
                confidence=0.65,
                score=2.4,
                probabilities={"0": 0.05, "1": 0.1, "2": 0.2, "3": 0.65},
            ),
        }

        rule_ok = RouteRule(
            name="billing_rule",
            target_queue="billing_support",
            target_model="gemini-2.5-flash",
            question_key="queue",
            expected_choice="billing",
            min_confidence=0.75,
        )
        matched, _ = rule_ok.matches(answers)
        self.assertTrue(matched)

        rule_low_conf = RouteRule(
            name="strict_noul",
            target_queue="tier2",
            target_model="gemini-2.5-pro",
            question_key="is_urgent",
            min_noul_prob=0.80,
            min_confidence=0.80,
        )
        matched_low, reason = rule_low_conf.matches(answers)
        self.assertFalse(matched_low)
        self.assertIn("Confidence", reason)

        rule_score = RouteRule(
            name="high_sev",
            target_queue="pager",
            target_model="gemini-2.5-pro",
            question_key="sev",
            min_score=2.0,
            min_confidence=0.60,
        )
        self.assertTrue(rule_score.matches(answers)[0])

    def test_usage_zero_output_tokens(self) -> None:
        usage = UsageStats(input_text_tokens=120, input_image_tokens=30)
        self.assertEqual(usage.total_input_tokens, 150)
        self.assertEqual(usage.output_tokens, 0)


if __name__ == "__main__":
    unittest.main()
