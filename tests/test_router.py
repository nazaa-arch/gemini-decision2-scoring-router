"""Unit tests for DecisionRouter, presets, threshold escalation, and batch triage."""

import unittest

from gemini_decision2_router.models import (
    DecisionQuestion,
    DecisionValidationError,
    QuestionType,
    RouteRule,
    RoutingPolicy,
)
from gemini_decision2_router.router import (
    create_default_router,
    parse_policy_dict,
    parse_questions_dict,
)


class TestRouter(unittest.TestCase):
    def setUp(self) -> None:
        self.router = create_default_router()

    def test_ticket_triage_preset_routes_accurately(self) -> None:
        billing = self.router.route_with_preset(
            "I was double charged on my invoice and want a refund.",
            preset_name="ticket_triage",
        )
        self.assertEqual(billing.target_queue, "billing_support")
        self.assertFalse(billing.escalated)

        replacement = self.router.route_with_preset(
            "My glass bottle arrived cracked and shattered in the package.",
            preset_name="ticket_triage",
        )
        self.assertEqual(replacement.target_queue, "fulfillment_replacements")

        sec = self.router.route_with_preset(
            "Suspicious unauthorized credential breach detected on admin account.",
            preset_name="ticket_triage",
        )
        self.assertEqual(sec.target_queue, "secops_oncall")
        self.assertEqual(sec.target_model, "gemini-2.5-pro")

    def test_alert_triage_and_intent_routing_presets(self) -> None:
        alert = self.router.route_with_preset(
            "P0 Sev1 production outage: checkout-api completely unreachable.",
            preset_name="alert_triage",
        )
        self.assertEqual(alert.target_queue, "pagerduty_sev1")

        intent = self.router.route_with_preset(
            "Help me debug a Python API 500 error in my SQL query handler.",
            preset_name="intent_routing",
        )
        self.assertEqual(intent.target_queue, "devtools_agent")

    def test_low_confidence_triggers_fallback_escalation(self) -> None:
        questions = {
            "topic": DecisionQuestion(
                key="topic",
                type=QuestionType.CHOICE,
                instructions="Pick a topic",
                criteria={"alpha": "Alpha systems", "beta": "Beta systems"},
            )
        }
        strict_policy = RoutingPolicy(
            name="ultra_strict",
            rules=(
                RouteRule(
                    name="alpha_only",
                    target_queue="alpha_queue",
                    target_model="gemini-2.5-flash",
                    question_key="topic",
                    expected_choice="alpha",
                    min_confidence=0.98,
                ),
            ),
            fallback_queue="human_review",
            fallback_model="gemini-2.5-pro",
            escalate_on_fallback=True,
        )
        decision = self.router.route("Ambiguous message with no keywords", questions, strict_policy)
        self.assertTrue(decision.escalated)
        self.assertEqual(decision.target_queue, "human_review")
        self.assertIsNone(decision.matched_rule)

    def test_batch_triage_and_metrics_tracking(self) -> None:
        items = [
            {"id": "T-1", "text": "Refund my duplicate invoice charge please."},
            {"id": "T-2", "text": "P0 Sev1 production database down outage!", "preset": "alert_triage"},
        ]
        summary = self.router.triage_batch(items)
        self.assertEqual(summary["count"], 2)
        self.assertEqual(len(summary["results"]), 2)
        snap = self.router.metrics.snapshot()
        self.assertEqual(snap["total_requests"], 2)
        self.assertEqual(snap["total_output_tokens"], 0)
        self.assertGreaterEqual(snap["latency_ms"]["p95"], snap["latency_ms"]["p50"])

    def test_unknown_preset_and_dict_parsers(self) -> None:
        with self.assertRaises(DecisionValidationError):
            self.router.route_with_preset("Hello", preset_name="does_not_exist")

        q = parse_questions_dict(
            {
                "kind": {
                    "type": "choice",
                    "instructions": "Classify",
                    "criteria": {"a": "Option A", "b": "Option B"},
                }
            }
        )
        p = parse_policy_dict(
            {
                "name": "p1",
                "rules": [
                    {
                        "name": "r1",
                        "target_queue": "q_a",
                        "question_key": "kind",
                        "expected_choice": "a",
                        "min_confidence": 0.4,
                    }
                ],
            }
        )
        self.assertIn("kind", q)
        self.assertEqual(p.rules[0].target_queue, "q_a")


if __name__ == "__main__":
    unittest.main()
