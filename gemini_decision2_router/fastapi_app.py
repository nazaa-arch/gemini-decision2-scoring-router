"""Optional FastAPI ASGI application wrapper for production Uvicorn deployments.

The core package and stdlib HTTP server require zero third-party packages.
When `fastapi` and `uvicorn` are installed, run:
    uvicorn gemini_decision2_router.fastapi_app:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

from typing import Any

from .backends import DEFAULT_MODEL, DecisionBackendError
from .models import DecisionValidationError
from .router import DecisionRouter, create_default_router, parse_policy_dict, parse_questions_dict


def create_fastapi_app(router: DecisionRouter | None = None) -> Any:
    """Create a FastAPI app exposing the Decision 2 scoring & routing endpoints."""
    try:
        from fastapi import FastAPI, HTTPException
        from fastapi.middleware.cors import CORSMiddleware
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError(
            "FastAPI is not installed. Install with `pip install fastapi uvicorn` "
            "or use the zero-dependency server via `python -m gemini_decision2_router serve`."
        ) from exc

    active_router = router or create_default_router()
    api = FastAPI(
        title="Gemini Decision 2 Scoring & Routing Microservice",
        version="0.1.0",
        description="Low-latency closed-ended probability scoring and intent routing.",
    )
    api.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @api.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "model": active_router.default_model,
            "presets": sorted(active_router.presets.keys()),
        }

    @api.get("/metrics")
    def metrics() -> dict[str, Any]:
        return active_router.metrics.snapshot()

    @api.get("/presets")
    def presets() -> dict[str, Any]:
        return {
            "presets": [
                {
                    "name": p.name,
                    "description": p.description,
                    "questions": {qk: qv.to_api_dict() for qk, qv in p.questions.items()},
                    "fallback_queue": p.policy.fallback_queue,
                    "fallback_model": p.policy.fallback_model,
                }
                for p in active_router.presets.values()
            ]
        }

    @api.post("/v1/decisions/evaluate")
    def evaluate(payload: dict[str, Any]) -> dict[str, Any]:
        try:
            text_input = str(payload.get("input", ""))
            questions = parse_questions_dict(payload.get("questions", {}))
            model = str(payload.get("model", DEFAULT_MODEL))
            return active_router.evaluate_only(text_input, questions, model=model).to_dict()
        except DecisionValidationError as exc:
            raise HTTPException(status_code=400, detail={"code": "validation_error", "message": str(exc)}) from exc
        except DecisionBackendError as exc:
            raise HTTPException(status_code=exc.status_code, detail={"code": exc.code, "message": str(exc)}) from exc

    @api.post("/v1/route")
    def route(payload: dict[str, Any]) -> dict[str, Any]:
        try:
            text_input = str(payload.get("input", ""))
            model = str(payload.get("model", DEFAULT_MODEL))
            preset = payload.get("preset")
            if preset:
                return active_router.route_with_preset(
                    text_input=text_input,
                    preset_name=str(preset),
                    model=model,
                ).to_dict()
            questions = parse_questions_dict(payload.get("questions", {}))
            policy = parse_policy_dict(payload.get("policy", {}))
            return active_router.route(
                text_input=text_input,
                questions=questions,
                policy=policy,
                model=model,
            ).to_dict()
        except DecisionValidationError as exc:
            raise HTTPException(status_code=400, detail={"code": "validation_error", "message": str(exc)}) from exc
        except DecisionBackendError as exc:
            raise HTTPException(status_code=exc.status_code, detail={"code": exc.code, "message": str(exc)}) from exc

    @api.post("/v1/triage/batch")
    def triage_batch(payload: dict[str, Any]) -> dict[str, Any]:
        try:
            items = payload.get("items", [])
            preset = str(payload.get("preset", "ticket_triage"))
            model = str(payload.get("model", DEFAULT_MODEL))
            return active_router.triage_batch(items=items, default_preset=preset, model=model)
        except DecisionValidationError as exc:
            raise HTTPException(status_code=400, detail={"code": "validation_error", "message": str(exc)}) from exc
        except DecisionBackendError as exc:
            raise HTTPException(status_code=exc.status_code, detail={"code": exc.code, "message": str(exc)}) from exc

    return api


try:
    app = create_fastapi_app()
except ImportError:
    app = None
