"""Built-in scoring and routing presets for tickets, alerts, and intents."""

from __future__ import annotations

from dataclasses import dataclass

from .models import DecisionQuestion, QuestionType, RouteRule, RoutingPolicy


@dataclass(frozen=True)
class RoutingPreset:
    """Bundled questions + routing policy for a common low-latency workflow."""

    name: str
    description: str
    questions: dict[str, DecisionQuestion]
    policy: RoutingPolicy


def build_builtin_presets() -> dict[str, RoutingPreset]:
    """Return ready-to-use presets for ticket classification, alert triage, and intent routing."""
    ticket_questions = {
        "is_urgent": DecisionQuestion(
            key="is_urgent",
            type=QuestionType.NOUL,
            instructions="Does this ticket describe an urgent outage, security breach, or immediate blocker?",
        ),
        "queue": DecisionQuestion(
            key="queue",
            type=QuestionType.CHOICE,
            instructions="Which customer support queue should handle this ticket?",
            criteria={
                "billing": "Payment, invoice, charge, refund, or subscription cancellation questions.",
                "replacements": "Damaged, cracked, defective, missing, or wrong shipped items.",
                "technical": "API errors, 500 responses, login/SSO failures, bugs, or outages.",
                "security": "Unauthorized access, phishing, credential leaks, or breach reports.",
                "general": "General product questions, feedback, or account inquiries.",
            },
        ),
        "severity_score": DecisionQuestion(
            key="severity_score",
            type=QuestionType.SCORE,
            instructions="Rate the customer impact severity from 0 (minor) to 3 (critical).",
            criteria=[
                "Informational question or minor cosmetic feedback with zero impact.",
                "Single-user friction or billing clarification with workaround.",
                "Degraded service, damaged shipment, or broken workflow for a customer.",
                "Critical outage, production failure, or security incident.",
            ],
        ),
    }
    ticket_policy = RoutingPolicy(
        name="ticket_triage",
        rules=(
            RouteRule(
                name="security_fast_track",
                target_queue="secops_oncall",
                target_model="gemini-2.5-pro",
                question_key="queue",
                expected_choice="security",
                min_confidence=0.35,
                priority=10,
            ),
            RouteRule(
                name="urgent_escalation",
                target_queue="tier2_incident",
                target_model="gemini-2.5-pro",
                question_key="is_urgent",
                min_noul_prob=0.65,
                min_confidence=0.65,
                priority=20,
            ),
            RouteRule(
                name="billing_desk",
                target_queue="billing_support",
                target_model="gemini-2.5-flash",
                question_key="queue",
                expected_choice="billing",
                min_confidence=0.35,
                priority=30,
            ),
            RouteRule(
                name="replacements_desk",
                target_queue="fulfillment_replacements",
                target_model="gemini-2.5-flash",
                question_key="queue",
                expected_choice="replacements",
                min_confidence=0.35,
                priority=40,
            ),
            RouteRule(
                name="technical_support",
                target_queue="tech_support_l1",
                target_model="gemini-2.5-flash",
                question_key="queue",
                expected_choice="technical",
                min_confidence=0.35,
                priority=50,
            ),
            RouteRule(
                name="general_faq_bot",
                target_queue="self_service_bot",
                target_model="gemini-2.5-flash-lite",
                question_key="queue",
                expected_choice="general",
                min_confidence=0.30,
                priority=60,
            ),
        ),
        fallback_queue="human_triage",
        fallback_model="gemini-2.5-pro",
        escalate_on_fallback=True,
        global_min_confidence=0.30,
    )

    alert_questions = {
        "severity": DecisionQuestion(
            key="severity",
            type=QuestionType.CHOICE,
            instructions="Classify the operational severity of this infrastructure alert.",
            criteria={
                "critical": "P0/Sev1 production outage, data loss, unreachable service, or active breach.",
                "high": "P1/Sev2 degraded latency, elevated 5xx error spike, or failing jobs.",
                "medium": "P2/Sev3 intermittent warnings, retries, or elevated queue lag.",
                "low": "Informational notice, healthy recovery, or minor non-impacting event.",
            },
        ),
        "needs_page": DecisionQuestion(
            key="needs_page",
            type=QuestionType.NOUL,
            instructions="Should an on-call engineer be paged immediately for this alert?",
        ),
    }
    alert_policy = RoutingPolicy(
        name="alert_triage",
        rules=(
            RouteRule(
                name="page_oncall_p0",
                target_queue="pagerduty_sev1",
                target_model="gemini-2.5-pro",
                question_key="severity",
                expected_choice="critical",
                min_confidence=0.38,
                priority=10,
            ),
            RouteRule(
                name="slack_oncall_p1",
                target_queue="sre_urgent_channel",
                target_model="gemini-2.5-flash",
                question_key="severity",
                expected_choice="high",
                min_confidence=0.35,
                priority=20,
            ),
            RouteRule(
                name="ticket_backlog_p2",
                target_queue="sre_backlog",
                target_model="gemini-2.5-flash-lite",
                question_key="severity",
                expected_choice="medium",
                min_confidence=0.32,
                priority=30,
            ),
            RouteRule(
                name="auto_archive_info",
                target_queue="observability_archive",
                target_model="none",
                question_key="severity",
                expected_choice="low",
                min_confidence=0.32,
                priority=40,
            ),
        ),
        fallback_queue="sre_triage",
        fallback_model="gemini-2.5-flash",
        escalate_on_fallback=True,
        global_min_confidence=0.30,
    )

    intent_questions = {
        "intent": DecisionQuestion(
            key="intent",
            type=QuestionType.CHOICE,
            instructions="Which downstream handler or model tier best matches this user request?",
            criteria={
                "fast_lookup": "Simple factual lookup, FAQ, definition, or status check.",
                "code_action": "Debugging, API integration, SQL query, or script troubleshooting.",
                "billing_ops": "Refunds, invoices, payment failures, or plan upgrades.",
                "complex_reasoning": "Multi-step architecture design, deep analysis, or ambiguous policy review.",
            },
        ),
        "contains_pii": DecisionQuestion(
            key="contains_pii",
            type=QuestionType.NOUL,
            instructions="Does the input contain sensitive personal data such as SSN, password, or card details?",
        ),
    }
    intent_policy = RoutingPolicy(
        name="intent_routing",
        rules=(
            RouteRule(
                name="pii_redaction_guard",
                target_queue="privacy_redaction_pipeline",
                target_model="gemini-2.5-flash",
                question_key="contains_pii",
                min_noul_prob=0.65,
                min_confidence=0.65,
                priority=5,
            ),
            RouteRule(
                name="fast_tier_lookup",
                target_queue="edge_cache_responder",
                target_model="gemini-2.5-flash-lite",
                question_key="intent",
                expected_choice="fast_lookup",
                min_confidence=0.32,
                priority=20,
            ),
            RouteRule(
                name="code_specialist",
                target_queue="devtools_agent",
                target_model="gemini-2.5-flash",
                question_key="intent",
                expected_choice="code_action",
                min_confidence=0.32,
                priority=30,
            ),
            RouteRule(
                name="billing_specialist",
                target_queue="billing_workflow",
                target_model="gemini-2.5-flash",
                question_key="intent",
                expected_choice="billing_ops",
                min_confidence=0.32,
                priority=40,
            ),
            RouteRule(
                name="reasoning_tier",
                target_queue="architect_agent",
                target_model="gemini-2.5-pro",
                question_key="intent",
                expected_choice="complex_reasoning",
                min_confidence=0.32,
                priority=50,
            ),
        ),
        fallback_queue="general_assistant",
        fallback_model="gemini-2.5-flash",
        escalate_on_fallback=True,
        global_min_confidence=0.30,
    )

    return {
        "ticket_triage": RoutingPreset(
            name="ticket_triage",
            description="Classify support tickets, score severity (0-3), and route to specialized queues.",
            questions=ticket_questions,
            policy=ticket_policy,
        ),
        "alert_triage": RoutingPreset(
            name="alert_triage",
            description="Triage infrastructure alerts into P0/P1/P2/Info escalation channels.",
            questions=alert_questions,
            policy=alert_policy,
        ),
        "intent_routing": RoutingPreset(
            name="intent_routing",
            description="Route user prompts to the cheapest capable model tier with PII guardrails.",
            questions=intent_questions,
            policy=intent_policy,
        ),
    }
