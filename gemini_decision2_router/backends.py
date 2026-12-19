"""Decision evaluation backends: zero-dependency local calibrator and Gemini REST client."""

from __future__ import annotations

from abc import ABC, abstractmethod
import json
import math
import os
import re
import time
import urllib.error
import urllib.request
from typing import Any

from .models import (
    DecisionAnswer,
    DecisionQuestion,
    DecisionResponse,
    DecisionValidationError,
    QuestionType,
    UsageStats,
)

DEFAULT_MODEL = "gemini-decision-2"
# Approximate input-only rate per 1M tokens; output tokens are strictly $0.
DEFAULT_INPUT_COST_PER_1M_USD = 0.075

_TOKEN_RE = re.compile(r"[a-z0-9]+")

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "have",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "was",
        "were",
        "what",
        "which",
        "with",
    }
)

# Domain-aligned lexical expansion signals to make zero-dependency scoring
# accurate out-of-the-box for ticket classification, alert triage, and intent routing.
_LEXICAL_PRIORS: dict[str, set[str]] = {
    "billing": {
        "invoice",
        "refund",
        "charge",
        "charged",
        "payment",
        "card",
        "subscription",
        "receipt",
        "overcharged",
        "double",
        "cancel",
        "pricing",
    },
    "replacements": {
        "damaged",
        "cracked",
        "broken",
        "missing",
        "wrong",
        "defective",
        "shattered",
        "scratched",
        "replacement",
        "exchange",
    },
    "technical": {
        "error",
        "500",
        "502",
        "503",
        "timeout",
        "crash",
        "crashing",
        "bug",
        "latency",
        "outage",
        "exception",
        "api",
        "login",
        "sso",
        "auth",
        "token",
        "failed",
    },
    "security": {
        "breach",
        "unauthorized",
        "exploit",
        "injection",
        "leak",
        "phishing",
        "ransomware",
        "compromised",
        "credential",
        "suspicious",
        "ddos",
        "cve",
        "attack",
    },
    "critical": {
        "p0",
        "sev1",
        "outage",
        "down",
        "unreachable",
        "breach",
        "data",
        "loss",
        "corruption",
        "production",
        "prod",
        "panic",
        "emergency",
        "critical",
    },
    "high": {
        "degraded",
        "spike",
        "p1",
        "sev2",
        "failing",
        "errors",
        "elevated",
        "throttled",
        "urgent",
        "broken",
    },
    "medium": {
        "warning",
        "slow",
        "retry",
        "intermittent",
        "p2",
        "sev3",
        "elevated",
        "lag",
    },
    "low": {
        "info",
        "informational",
        "minor",
        "cosmetic",
        "typo",
        "p3",
        "notice",
        "healthy",
        "question",
    },
    "urgent": {
        "immediately",
        "asap",
        "urgent",
        "outage",
        "down",
        "production",
        "critical",
        "blocked",
        "emergency",
        "breach",
    },
    "positive_yes": {
        "yes",
        "confirm",
        "confirmed",
        "damaged",
        "cracked",
        "broken",
        "down",
        "outage",
        "unauthorized",
        "breach",
        "refund",
        "failed",
        "error",
        "critical",
        "urgent",
        "pii",
        "ssn",
        "password",
    },
    "negative_no": {
        "healthy",
        "resolved",
        "normal",
        "ok",
        "false",
        "none",
        "general",
        "curious",
        "feedback",
        "suggestion",
    },
}


def estimate_tokens(text: str) -> int:
    """Fast heuristic token estimator (~4 chars/token)."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def estimate_cost_usd(
    input_tokens: int,
    input_cost_per_1m_usd: float = DEFAULT_INPUT_COST_PER_1M_USD,
) -> float:
    """Compute cost with guaranteed $0 output token pricing."""
    return (max(0, input_tokens) / 1_000_000.0) * input_cost_per_1m_usd


def _tokenize(text: str) -> list[str]:
    return [tok for tok in _TOKEN_RE.findall(text.lower()) if tok not in _STOPWORDS]


def _expand_tokens(tokens: list[str]) -> set[str]:
    expanded = set(tokens)
    for tok in tokens:
        for group_key, synonyms in _LEXICAL_PRIORS.items():
            if group_key in {"positive_yes", "negative_no"}:
                continue
            if tok == group_key or tok in synonyms:
                expanded.add(group_key)
                expanded.update(synonyms)
    return expanded


def _softmax(logits: list[float], temperature: float = 1.0) -> list[float]:
    if not logits:
        return []
    t = max(0.05, temperature)
    scaled = [x / t for x in logits]
    m = max(scaled)
    exps = [math.exp(x - m) for x in scaled]
    total = sum(exps)
    return [e / total for e in exps]


def _clamp_prob(p: float) -> float:
    return min(0.99, max(0.01, p))


class DecisionBackendError(RuntimeError):
    """Raised when a backend fails or returns a safety block."""

    def __init__(self, message: str, code: str = "backend_error", status_code: int = 502) -> None:
        super().__init__(message)
        self.code = code
        self.status_code = status_code


class DecisionBackend(ABC):
    """Abstract interface for evaluating closed-ended Gemini Decision questions."""

    @abstractmethod
    def evaluate(
        self,
        text_input: str,
        questions: dict[str, DecisionQuestion],
        model: str = DEFAULT_MODEL,
    ) -> DecisionResponse:
        """Evaluate all questions independently against the shared input."""


class LocalCalibrationBackend(DecisionBackend):
    """Zero-dependency calibrated probability engine modeling Gemini Decision 2.

    Useful for local development, offline CI testing, deterministic policy verification,
    and ultra-low-latency pre-filtering without external network calls.
    """

    def __init__(
        self,
        temperature: float = 0.75,
        input_cost_per_1m_usd: float = DEFAULT_INPUT_COST_PER_1M_USD,
        blocked_terms: tuple[str, ...] = ("__trigger_safety_block__",),
    ) -> None:
        self.temperature = temperature
        self.input_cost_per_1m_usd = input_cost_per_1m_usd
        self.blocked_terms = tuple(term.lower() for term in blocked_terms)

    def evaluate(
        self,
        text_input: str,
        questions: dict[str, DecisionQuestion],
        model: str = DEFAULT_MODEL,
    ) -> DecisionResponse:
        if not text_input or not text_input.strip():
            raise DecisionValidationError("text_input must be a non-empty string.")
        if not questions:
            raise DecisionValidationError("At least one question is required.")
        if len(questions) > 1000:
            raise DecisionValidationError("Maximum 1,000 questions per request.")

        lower_input = text_input.lower()
        for term in self.blocked_terms:
            if term and term in lower_input:
                raise DecisionBackendError(
                    "Request blocked due to safety violations. Please modify your input and retry.",
                    code="safety",
                    status_code=400,
                )

        started = time.perf_counter()
        raw_input_tokens = _tokenize(text_input)
        input_tokens_set = set(raw_input_tokens)
        expanded_input = _expand_tokens(raw_input_tokens)

        answers: dict[str, DecisionAnswer] = {}
        total_prompt_tokens = estimate_tokens(text_input)

        for key, question in questions.items():
            total_prompt_tokens += estimate_tokens(question.instructions)
            if question.type == QuestionType.NOUL:
                answers[key] = self._score_noul(key, question, input_tokens_set, expanded_input)
            elif question.type == QuestionType.CHOICE:
                assert isinstance(question.criteria, dict)
                for opt_k, opt_desc in question.criteria.items():
                    total_prompt_tokens += estimate_tokens(opt_k) + estimate_tokens(opt_desc)
                answers[key] = self._score_choice(key, question, input_tokens_set, expanded_input)
            elif question.type == QuestionType.SCORE:
                assert isinstance(question.criteria, list)
                for level_desc in question.criteria:
                    total_prompt_tokens += estimate_tokens(level_desc)
                answers[key] = self._score_rubric(key, question, input_tokens_set, expanded_input)

        elapsed_ms = max(0.05, (time.perf_counter() - started) * 1000.0)
        usage = UsageStats(input_text_tokens=total_prompt_tokens, output_tokens=0)
        cost_usd = estimate_cost_usd(usage.total_input_tokens, self.input_cost_per_1m_usd)

        return DecisionResponse(
            model=model,
            backend="local-calibration",
            answers=answers,
            usage=usage,
            latency_ms=elapsed_ms,
            cost_usd=cost_usd,
        )

    def _score_noul(
        self,
        key: str,
        question: DecisionQuestion,
        input_tokens: set[str],
        expanded_input: set[str],
    ) -> DecisionAnswer:
        inst_tokens = _tokenize(question.instructions)
        inst_set = set(inst_tokens)
        direct_hits = len(input_tokens & inst_set)

        # Look for semantic alignment with instruction keywords and domain priors
        expanded_inst = _expand_tokens(inst_tokens)
        semantic_hits = len(expanded_input & expanded_inst)
        neg_hits = len(input_tokens & _LEXICAL_PRIORS["negative_no"])
        pos_hits = len(input_tokens & _LEXICAL_PRIORS["positive_yes"]) if (direct_hits > 0 or semantic_hits > 0) else 0

        logit = -0.35 + (direct_hits * 0.95) + (min(semantic_hits, 4) * 0.25) + (pos_hits * 0.20) - (neg_hits * 0.55)
        p_yes = _clamp_prob(1.0 / (1.0 + math.exp(-logit / max(0.2, self.temperature))))
        confidence = max(p_yes, 1.0 - p_yes)
        return DecisionAnswer(
            key=key,
            type=QuestionType.NOUL,
            confidence=confidence,
            noul=p_yes,
        )

    def _score_choice(
        self,
        key: str,
        question: DecisionQuestion,
        input_tokens: set[str],
        expanded_input: set[str],
    ) -> DecisionAnswer:
        assert isinstance(question.criteria, dict)
        # Sort option keys alphabetically just like the Decisions API specification
        sorted_keys = sorted(question.criteria.keys())
        logits: list[float] = []

        for opt_key in sorted_keys:
            desc = question.criteria[opt_key]
            opt_tokens = _tokenize(f"{opt_key} {desc}")
            opt_set = set(opt_tokens)
            opt_expanded = _expand_tokens(opt_tokens)

            exact_overlap = len(input_tokens & opt_set)
            prior_overlap = len(expanded_input & opt_expanded)
            key_hit = 1.0 if opt_key.lower() in expanded_input else 0.0

            # Give catch-all keys like "other" / "general" a slight base prior only when
            # specific options have zero overlap.
            base_prior = 0.25 if opt_key.lower() in {"other", "general", "info"} else 0.0
            logit = base_prior + (exact_overlap * 1.35) + (prior_overlap * 0.35) + (key_hit * 0.9)
            logits.append(logit)

        probs = _softmax(logits, temperature=self.temperature)
        prob_map = {opt_key: probs[idx] for idx, opt_key in enumerate(sorted_keys)}
        best_key = max(sorted_keys, key=lambda k: prob_map[k])
        return DecisionAnswer(
            key=key,
            type=QuestionType.CHOICE,
            confidence=prob_map[best_key],
            choice=best_key,
            probabilities=prob_map,
        )

    def _score_rubric(
        self,
        key: str,
        question: DecisionQuestion,
        input_tokens: set[str],
        expanded_input: set[str],
    ) -> DecisionAnswer:
        assert isinstance(question.criteria, list)
        logits: list[float] = []
        for idx, level_desc in enumerate(question.criteria):
            lvl_tokens = _tokenize(level_desc)
            lvl_set = set(lvl_tokens)
            lvl_expanded = _expand_tokens(lvl_tokens)

            exact_overlap = len(input_tokens & lvl_set)
            prior_overlap = len(expanded_input & lvl_expanded)
            # Mild centering prior for middle levels when signal is sparse
            mid = (len(question.criteria) - 1) / 2.0
            center_prior = -0.05 * abs(idx - mid)
            logits.append(center_prior + (exact_overlap * 1.25) + (prior_overlap * 0.35))

        probs = _softmax(logits, temperature=self.temperature)
        expected_score = sum(idx * probs[idx] for idx in range(len(probs)))
        prob_map = {str(idx): probs[idx] for idx in range(len(probs))}
        return DecisionAnswer(
            key=key,
            type=QuestionType.SCORE,
            confidence=max(probs),
            score=expected_score,
            probabilities=prob_map,
        )


class GeminiDecisionsRestBackend(DecisionBackend):
    """Live REST client for the Google Gemini Decisions API (/v1beta/decisions).

    Uses Python's built-in urllib.request so zero third-party HTTP dependencies are needed.
    """

    def __init__(
        self,
        api_key: str | None = None,
        endpoint: str = "https://generativelanguage.googleapis.com/v1beta/decisions",
        timeout_seconds: float = 5.0,
        input_cost_per_1m_usd: float = DEFAULT_INPUT_COST_PER_1M_USD,
    ) -> None:
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY", "")
        self.endpoint = endpoint
        self.timeout_seconds = timeout_seconds
        self.input_cost_per_1m_usd = input_cost_per_1m_usd

    def evaluate(
        self,
        text_input: str,
        questions: dict[str, DecisionQuestion],
        model: str = DEFAULT_MODEL,
    ) -> DecisionResponse:
        if not self.api_key:
            raise DecisionBackendError(
                "GEMINI_API_KEY is not configured for live Gemini Decisions API calls.",
                code="missing_api_key",
                status_code=401,
            )
        if not text_input or not text_input.strip():
            raise DecisionValidationError("text_input must be a non-empty string.")
        if not questions:
            raise DecisionValidationError("At least one question is required.")

        payload = {
            "model": model,
            "input": text_input,
            "questions": {k: q.to_api_dict() for k, q in questions.items()},
        }
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url=self.endpoint,
            data=body,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "x-goog-api-key": self.api_key,
            },
        )

        started = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")
            try:
                err_json = json.loads(err_body).get("error", {})
                code = str(err_json.get("code", "http_error"))
                msg = str(err_json.get("message", err_body))
            except json.JSONDecodeError:
                code = "http_error"
                msg = err_body or str(exc)
            raise DecisionBackendError(msg, code=code, status_code=exc.code) from exc
        except urllib.error.URLError as exc:
            raise DecisionBackendError(
                f"Network error calling Gemini Decisions API: {exc.reason}",
                code="network_error",
                status_code=503,
            ) from exc

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        answers = self._parse_answers(raw.get("answers", {}))
        usage_raw = raw.get("usage", {})
        usage = UsageStats(
            input_text_tokens=int(usage_raw.get("inputTextTokens", estimate_tokens(text_input))),
            input_image_tokens=int(usage_raw.get("inputImageTokens", 0)),
            input_audio_tokens=int(usage_raw.get("inputAudioTokens", 0)),
            output_tokens=0,
        )
        return DecisionResponse(
            model=model,
            backend="gemini-decisions-rest",
            answers=answers,
            usage=usage,
            latency_ms=elapsed_ms,
            cost_usd=estimate_cost_usd(usage.total_input_tokens, self.input_cost_per_1m_usd),
        )

    @staticmethod
    def _parse_answers(raw_answers: dict[str, Any]) -> dict[str, DecisionAnswer]:
        parsed: dict[str, DecisionAnswer] = {}
        for key, item in raw_answers.items():
            qtype = QuestionType(item["type"])
            confidence = float(item.get("confidence", 0.0))
            if qtype == QuestionType.NOUL:
                parsed[key] = DecisionAnswer(
                    key=key,
                    type=qtype,
                    confidence=confidence,
                    noul=float(item["noul"]),
                )
            elif qtype == QuestionType.CHOICE:
                probs = {str(k): float(v) for k, v in item.get("probabilities", {}).items()}
                parsed[key] = DecisionAnswer(
                    key=key,
                    type=qtype,
                    confidence=confidence,
                    choice=str(item["choice"]),
                    probabilities=probs,
                )
            elif qtype == QuestionType.SCORE:
                probs_raw = item.get("probabilities", {})
                if isinstance(probs_raw, list):
                    probs = {str(i): float(v) for i, v in enumerate(probs_raw)}
                else:
                    probs = {str(k): float(v) for k, v in probs_raw.items()}
                parsed[key] = DecisionAnswer(
                    key=key,
                    type=qtype,
                    confidence=confidence,
                    score=float(item["score"]),
                    probabilities=probs,
                )
        return parsed
