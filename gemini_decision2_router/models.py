"""Data models and validation for Gemini Decision 2 scoring and routing."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import re
from typing import Any

KEY_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


class QuestionType(str, Enum):
    """Supported closed-ended question types in the Gemini Decisions API."""

    NOUL = "noul"
    CHOICE = "choice"
    SCORE = "score"


class DecisionValidationError(ValueError):
    """Raised when a question, answer, or routing rule is malformed."""


@dataclass(frozen=True)
class DecisionQuestion:
    """A single closed-ended question evaluated against a shared input."""

    key: str
    type: QuestionType
    instructions: str
    criteria: dict[str, str] | list[str] | None = None

    def __post_init__(self) -> None:
        if not KEY_PATTERN.match(self.key):
            raise DecisionValidationError(
                f"Invalid question key '{self.key}': must match ^[A-Za-z0-9_-]{{1,64}}$."
            )
        if not self.instructions or not self.instructions.strip():
            raise DecisionValidationError(
                f"Question '{self.key}' requires non-empty instructions."
            )
        qtype = QuestionType(self.type)
        object.__setattr__(self, "type", qtype)

        if qtype == QuestionType.NOUL:
            if self.criteria is not None:
                raise DecisionValidationError(
                    f"Question '{self.key}' of type 'noul' must not define criteria."
                )
        elif qtype == QuestionType.CHOICE:
            if not isinstance(self.criteria, dict) or not (2 <= len(self.criteria) <= 255):
                raise DecisionValidationError(
                    f"Question '{self.key}' of type 'choice' requires a dict of 2..255 options."
                )
            for opt_key, desc in self.criteria.items():
                if not opt_key or not isinstance(desc, str) or not desc.strip():
                    raise DecisionValidationError(
                        f"Option '{opt_key}' in question '{self.key}' must have a non-empty description."
                    )
        elif qtype == QuestionType.SCORE:
            if not isinstance(self.criteria, list) or not (2 <= len(self.criteria) <= 255):
                raise DecisionValidationError(
                    f"Question '{self.key}' of type 'score' requires a list of 2..255 rubric levels."
                )
            for idx, desc in enumerate(self.criteria):
                if not isinstance(desc, str) or not desc.strip():
                    raise DecisionValidationError(
                        f"Score level {idx} in question '{self.key}' must be a non-empty string."
                    )

    def to_api_dict(self) -> dict[str, Any]:
        """Serialize into the Gemini Decisions API question payload."""
        payload: dict[str, Any] = {
            "type": self.type.value,
            "instructions": self.instructions,
        }
        if self.criteria is not None:
            payload["criteria"] = self.criteria
        return payload


@dataclass(frozen=True)
class DecisionAnswer:
    """Calibrated probability output for a single decision question."""

    key: str
    type: QuestionType
    confidence: float
    noul: float | None = None
    choice: str | None = None
    score: float | None = None
    probabilities: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert to JSON-serializable dictionary."""
        data: dict[str, Any] = {
            "key": self.key,
            "type": self.type.value,
            "confidence": round(self.confidence, 6),
        }
        if self.type == QuestionType.NOUL and self.noul is not None:
            data["noul"] = round(self.noul, 6)
        elif self.type == QuestionType.CHOICE:
            data["choice"] = self.choice
            data["probabilities"] = {k: round(v, 6) for k, v in self.probabilities.items()}
        elif self.type == QuestionType.SCORE:
            data["score"] = round(self.score or 0.0, 6)
            data["probabilities"] = {k: round(v, 6) for k, v in self.probabilities.items()}
        return data


@dataclass(frozen=True)
class UsageStats:
    """Token accounting reflecting $0 output tokens in Gemini Decision models."""

    input_text_tokens: int
    input_image_tokens: int = 0
    input_audio_tokens: int = 0
    output_tokens: int = 0

    @property
    def total_input_tokens(self) -> int:
        return self.input_text_tokens + self.input_image_tokens + self.input_audio_tokens

    def to_dict(self) -> dict[str, int]:
        return {
            "input_text_tokens": self.input_text_tokens,
            "input_image_tokens": self.input_image_tokens,
            "input_audio_tokens": self.input_audio_tokens,
            "total_input_tokens": self.total_input_tokens,
            "output_tokens": self.output_tokens,
        }


@dataclass(frozen=True)
class DecisionResponse:
    """Complete response returned by a DecisionBackend."""

    model: str
    backend: str
    answers: dict[str, DecisionAnswer]
    usage: UsageStats
    latency_ms: float
    cost_usd: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "backend": self.backend,
            "latency_ms": round(self.latency_ms, 2),
            "cost_usd": round(self.cost_usd, 8),
            "usage": self.usage.to_dict(),
            "answers": {k: v.to_dict() for k, v in self.answers.items()},
        }


@dataclass(frozen=True)
class RouteRule:
    """Threshold-driven routing rule evaluated against DecisionAnswers."""

    name: str
    target_queue: str
    target_model: str
    question_key: str
    priority: int = 100
    min_confidence: float = 0.60
    expected_choice: str | None = None
    min_noul_prob: float | None = None
    max_noul_prob: float | None = None
    min_score: float | None = None
    max_score: float | None = None

    def __post_init__(self) -> None:
        if not (0.0 <= self.min_confidence <= 1.0):
            raise DecisionValidationError("min_confidence must be in [0.0, 1.0].")
        if self.min_noul_prob is not None and not (0.0 <= self.min_noul_prob <= 1.0):
            raise DecisionValidationError("min_noul_prob must be in [0.0, 1.0].")
        if self.max_noul_prob is not None and not (0.0 <= self.max_noul_prob <= 1.0):
            raise DecisionValidationError("max_noul_prob must be in [0.0, 1.0].")

    def matches(self, answers: dict[str, DecisionAnswer]) -> tuple[bool, str]:
        """Check whether the rule's conditions and confidence threshold are satisfied."""
        ans = answers.get(self.question_key)
        if ans is None:
            return False, f"Missing answer for question '{self.question_key}'."

        if ans.confidence < self.min_confidence:
            return (
                False,
                f"Confidence {ans.confidence:.3f} < threshold {self.min_confidence:.3f} on '{self.question_key}'.",
            )

        if ans.type == QuestionType.CHOICE:
            if self.expected_choice is not None and ans.choice != self.expected_choice:
                return (
                    False,
                    f"Choice '{ans.choice}' != expected '{self.expected_choice}'.",
                )
            return True, f"Matched choice '{ans.choice}' with confidence {ans.confidence:.3f}."

        if ans.type == QuestionType.NOUL:
            prob = ans.noul if ans.noul is not None else 0.0
            if self.min_noul_prob is not None and prob < self.min_noul_prob:
                return False, f"Noul P(yes)={prob:.3f} < {self.min_noul_prob:.3f}."
            if self.max_noul_prob is not None and prob > self.max_noul_prob:
                return False, f"Noul P(yes)={prob:.3f} > {self.max_noul_prob:.3f}."
            return True, f"Matched noul P(yes)={prob:.3f} with confidence {ans.confidence:.3f}."

        if ans.type == QuestionType.SCORE:
            score_val = ans.score if ans.score is not None else 0.0
            if self.min_score is not None and score_val < self.min_score:
                return False, f"Score {score_val:.3f} < {self.min_score:.3f}."
            if self.max_score is not None and score_val > self.max_score:
                return False, f"Score {score_val:.3f} > {self.max_score:.3f}."
            return True, f"Matched score {score_val:.3f} with confidence {ans.confidence:.3f}."

        return False, "Unsupported answer type."


@dataclass(frozen=True)
class RoutingPolicy:
    """Ordered collection of RouteRules plus fallback and escalation defaults."""

    name: str
    rules: tuple[RouteRule, ...]
    fallback_queue: str = "human_triage"
    fallback_model: str = "gemini-2.5-pro"
    escalate_on_fallback: bool = True
    global_min_confidence: float = 0.55

    def __post_init__(self) -> None:
        if not (0.0 <= self.global_min_confidence <= 1.0):
            raise DecisionValidationError("global_min_confidence must be in [0.0, 1.0].")


@dataclass(frozen=True)
class RoutingDecision:
    """Final routing outcome for an evaluated payload."""

    policy_name: str
    target_queue: str
    target_model: str
    matched_rule: str | None
    escalated: bool
    confidence: float
    reasons: list[str]
    response: DecisionResponse

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy_name": self.policy_name,
            "target_queue": self.target_queue,
            "target_model": self.target_model,
            "matched_rule": self.matched_rule,
            "escalated": self.escalated,
            "confidence": round(self.confidence, 6),
            "reasons": self.reasons,
            "decision": self.response.to_dict(),
        }
