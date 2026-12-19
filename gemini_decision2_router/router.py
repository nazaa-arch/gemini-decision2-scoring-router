"""Core scoring & routing orchestrator with latency and zero-output-cost telemetry."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import threading
from typing import Any

from .backends import DEFAULT_MODEL, DecisionBackend, LocalCalibrationBackend
from .models import (
    DecisionQuestion,
    DecisionResponse,
    DecisionValidationError,
    QuestionType,
    RouteRule,
    RoutingDecision,
    RoutingPolicy,
)
from .presets import RoutingPreset, build_builtin_presets


@dataclass
class MetricsTracker:
    """Thread-safe telemetry aggregator for routing throughput, latency, and cost."""

    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    total_requests: int = 0
    total_escalations: int = 0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_cost_usd: float = 0.0
    latencies_ms: list[float] = field(default_factory=list)
    queue_counts: dict[str, int] = field(default_factory=dict)

    def record(self, decision: RoutingDecision) -> None:
        with self._lock:
            self.total_requests += 1
            if decision.escalated:
                self.total_escalations += 1
            self.total_input_tokens += decision.response.usage.total_input_tokens
            self.total_output_tokens += decision.response.usage.output_tokens
            self.total_cost_usd += decision.response.cost_usd
            self.latencies_ms.append(decision.response.latency_ms)
            if len(self.latencies_ms) > 5000:
                self.latencies_ms = self.latencies_ms[-5000:]
            self.queue_counts[decision.target_queue] = (
                self.queue_counts.get(decision.target_queue, 0) + 1
            )

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            sorted_lat = sorted(self.latencies_ms)
            count = len(sorted_lat)
            avg_ms = sum(sorted_lat) / count if count else 0.0
            p50_ms = _percentile(sorted_lat, 50)
            p95_ms = _percentile(sorted_lat, 95)
            esc_rate = (
                self.total_escalations / self.total_requests if self.total_requests else 0.0
            )
            return {
                "total_requests": self.total_requests,
                "total_escalations": self.total_escalations,
                "escalation_rate": round(esc_rate, 4),
                "total_input_tokens": self.total_input_tokens,
                "total_output_tokens": self.total_output_tokens,
                "total_cost_usd": round(self.total_cost_usd, 8),
                "latency_ms": {
                    "avg": round(avg_ms, 2),
                    "p50": round(p50_ms, 2),
                    "p95": round(p95_ms, 2),
                },
                "queue_counts": dict(self.queue_counts),
            }


def _percentile(sorted_values: list[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return sorted_values[0]
    rank = (pct / 100.0) * (len(sorted_values) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return sorted_values[lo]
    weight = rank - lo
    return sorted_values[lo] * (1.0 - weight) + sorted_values[hi] * weight


def parse_questions_dict(raw_questions: dict[str, Any]) -> dict[str, DecisionQuestion]:
    """Convert raw JSON-style question definitions into validated DecisionQuestion objects."""
    if not isinstance(raw_questions, dict) or not raw_questions:
        raise DecisionValidationError("questions must be a non-empty object mapping keys to specs.")
    parsed: dict[str, DecisionQuestion] = {}
    for key, spec in raw_questions.items():
        if not isinstance(spec, dict):
            raise DecisionValidationError(f"Question '{key}' specification must be an object.")
        qtype = QuestionType(spec.get("type", ""))
        parsed[key] = DecisionQuestion(
            key=key,
            type=qtype,
            instructions=str(spec.get("instructions", "")),
            criteria=spec.get("criteria"),
        )
    return parsed


def parse_policy_dict(raw_policy: dict[str, Any]) -> RoutingPolicy:
    """Convert raw JSON-style policy definition into a validated RoutingPolicy."""
    if not isinstance(raw_policy, dict):
        raise DecisionValidationError("policy must be an object.")
    raw_rules = raw_policy.get("rules", [])
    if not isinstance(raw_rules, list):
        raise DecisionValidationError("policy.rules must be a list.")

    rules: list[RouteRule] = []
    for idx, item in enumerate(raw_rules):
        if not isinstance(item, dict):
            raise DecisionValidationError(f"Rule at index {idx} must be an object.")
        rules.append(
            RouteRule(
                name=str(item.get("name", f"rule_{idx}")),
                target_queue=str(item["target_queue"]),
                target_model=str(item.get("target_model", "gemini-2.5-flash")),
                question_key=str(item["question_key"]),
                priority=int(item.get("priority", 100 + idx)),
                min_confidence=float(item.get("min_confidence", 0.60)),
                expected_choice=item.get("expected_choice"),
                min_noul_prob=(
                    float(item["min_noul_prob"]) if item.get("min_noul_prob") is not None else None
                ),
                max_noul_prob=(
                    float(item["max_noul_prob"]) if item.get("max_noul_prob") is not None else None
                ),
                min_score=float(item["min_score"]) if item.get("min_score") is not None else None,
                max_score=float(item["max_score"]) if item.get("max_score") is not None else None,
            )
        )

    return RoutingPolicy(
        name=str(raw_policy.get("name", "custom_policy")),
        rules=tuple(rules),
        fallback_queue=str(raw_policy.get("fallback_queue", "human_triage")),
        fallback_model=str(raw_policy.get("fallback_model", "gemini-2.5-pro")),
        escalate_on_fallback=bool(raw_policy.get("escalate_on_fallback", True)),
        global_min_confidence=float(raw_policy.get("global_min_confidence", 0.55)),
    )


class DecisionRouter:
    """Low-latency probability scoring & deterministic intent-routing engine."""

    def __init__(
        self,
        backend: DecisionBackend | None = None,
        presets: dict[str, RoutingPreset] | None = None,
        default_model: str = DEFAULT_MODEL,
    ) -> None:
        self.backend = backend or LocalCalibrationBackend()
        self.presets = presets if presets is not None else build_builtin_presets()
        self.default_model = default_model
        self.metrics = MetricsTracker()

    def evaluate_only(
        self,
        text_input: str,
        questions: dict[str, DecisionQuestion],
        model: str | None = None,
    ) -> DecisionResponse:
        """Run raw calibrated scoring without applying a routing policy."""
        return self.backend.evaluate(
            text_input=text_input,
            questions=questions,
            model=model or self.default_model,
        )

    def route(
        self,
        text_input: str,
        questions: dict[str, DecisionQuestion],
        policy: RoutingPolicy,
        model: str | None = None,
    ) -> RoutingDecision:
        """Evaluate questions and deterministically pick the highest-priority matching rule."""
        response = self.evaluate_only(text_input=text_input, questions=questions, model=model)
        ordered_rules = sorted(policy.rules, key=lambda r: r.priority)
        reasons: list[str] = []

        max_conf = max((ans.confidence for ans in response.answers.values()), default=0.0)

        for rule in ordered_rules:
            matched, reason = rule.matches(response.answers)
            reasons.append(f"[{rule.name}] {reason}")
            if matched:
                if max_conf < policy.global_min_confidence:
                    reasons.append(
                        f"Global confidence {max_conf:.3f} < global_min_confidence {policy.global_min_confidence:.3f}; escalating."
                    )
                    break
                decision = RoutingDecision(
                    policy_name=policy.name,
                    target_queue=rule.target_queue,
                    target_model=rule.target_model,
                    matched_rule=rule.name,
                    escalated=False,
                    confidence=response.answers[rule.question_key].confidence,
                    reasons=reasons,
                    response=response,
                )
                self.metrics.record(decision)
                return decision

        reasons.append(
            f"No rule matched above threshold; routing to fallback queue '{policy.fallback_queue}'."
        )
        decision = RoutingDecision(
            policy_name=policy.name,
            target_queue=policy.fallback_queue,
            target_model=policy.fallback_model,
            matched_rule=None,
            escalated=policy.escalate_on_fallback,
            confidence=max_conf,
            reasons=reasons,
            response=response,
        )
        self.metrics.record(decision)
        return decision

    def route_with_preset(
        self,
        text_input: str,
        preset_name: str = "ticket_triage",
        model: str | None = None,
    ) -> RoutingDecision:
        """Evaluate and route using one of the built-in presets."""
        preset = self.presets.get(preset_name)
        if preset is None:
            available = ", ".join(sorted(self.presets.keys()))
            raise DecisionValidationError(
                f"Unknown preset '{preset_name}'. Available presets: {available}."
            )
        return self.route(
            text_input=text_input,
            questions=preset.questions,
            policy=preset.policy,
            model=model,
        )

    def triage_batch(
        self,
        items: list[dict[str, Any]],
        default_preset: str = "ticket_triage",
        model: str | None = None,
    ) -> dict[str, Any]:
        """Process a batch of tickets/alerts and return per-item decisions plus summary."""
        if not isinstance(items, list) or not items:
            raise DecisionValidationError("items must be a non-empty list of objects.")

        results: list[dict[str, Any]] = []
        queue_summary: dict[str, int] = {}
        escalated_count = 0
        total_cost = 0.0

        for idx, item in enumerate(items):
            if not isinstance(item, dict):
                raise DecisionValidationError(f"Batch item at index {idx} must be an object.")
            item_id = str(item.get("id", f"item_{idx + 1}"))
            text = str(item.get("text", item.get("input", "")))
            preset_name = str(item.get("preset", default_preset))

            decision = self.route_with_preset(
                text_input=text,
                preset_name=preset_name,
                model=model,
            )
            if decision.escalated:
                escalated_count += 1
            total_cost += decision.response.cost_usd
            queue_summary[decision.target_queue] = queue_summary.get(decision.target_queue, 0) + 1

            payload = decision.to_dict()
            payload["id"] = item_id
            results.append(payload)

        return {
            "count": len(results),
            "escalated_count": escalated_count,
            "total_cost_usd": round(total_cost, 8),
            "queue_summary": queue_summary,
            "results": results,
        }


def create_default_router(use_live_api: bool = False) -> DecisionRouter:
    """Factory creating a DecisionRouter with either local calibration or Gemini REST."""
    if use_live_api:
        from .backends import GeminiDecisionsRestBackend

        return DecisionRouter(backend=GeminiDecisionsRestBackend())
    return DecisionRouter(backend=LocalCalibrationBackend())
