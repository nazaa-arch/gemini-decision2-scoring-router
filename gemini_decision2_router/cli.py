"""Command-line interface for Gemini Decision 2 scoring & routing."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Sequence

from .backends import DEFAULT_MODEL, DecisionBackendError
from .models import DecisionValidationError
from .router import create_default_router, parse_questions_dict
from .server import serve_forever


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gemini-decision2-router",
        description="Low-latency Gemini Decision 2 scoring, triage, and intent-routing CLI.",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Use live Gemini Decisions REST API (requires GEMINI_API_KEY env var).",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Model ID to target (default: {DEFAULT_MODEL}).",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    # route
    route_p = subparsers.add_parser("route", help="Score and route a single text input using a preset.")
    route_p.add_argument("--text", required=True, help="Input text (ticket, alert, or user prompt).")
    route_p.add_argument(
        "--preset",
        default="ticket_triage",
        choices=["ticket_triage", "alert_triage", "intent_routing"],
        help="Routing preset to apply.",
    )

    # evaluate
    eval_p = subparsers.add_parser("evaluate", help="Evaluate raw noul/choice/score questions from JSON.")
    eval_p.add_argument("--text", required=True, help="Shared input text.")
    eval_p.add_argument(
        "--questions-file",
        required=True,
        help="Path to JSON file mapping question keys to question specs.",
    )

    # triage-batch
    batch_p = subparsers.add_parser("triage-batch", help="Batch-triage a JSON array of tickets/alerts.")
    batch_p.add_argument("--input-file", required=True, help="Path to JSON file containing list of items.")
    batch_p.add_argument(
        "--preset",
        default="ticket_triage",
        choices=["ticket_triage", "alert_triage", "intent_routing"],
        help="Default preset when items omit 'preset'.",
    )

    # serve
    serve_p = subparsers.add_parser("serve", help="Start the zero-dependency HTTP microservice.")
    serve_p.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    serve_p.add_argument("--port", type=int, default=8080, help="Bind port (default: 8080).")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    router = create_default_router(use_live_api=args.live)

    try:
        if args.command == "route":
            decision = router.route_with_preset(
                text_input=args.text,
                preset_name=args.preset,
                model=args.model,
            )
            print(json.dumps(decision.to_dict(), indent=2))
            return 0

        if args.command == "evaluate":
            raw = json.loads(Path(args.questions_file).read_text(encoding="utf-8"))
            questions = parse_questions_dict(raw)
            response = router.evaluate_only(
                text_input=args.text,
                questions=questions,
                model=args.model,
            )
            print(json.dumps(response.to_dict(), indent=2))
            return 0

        if args.command == "triage-batch":
            items = json.loads(Path(args.input_file).read_text(encoding="utf-8"))
            summary = router.triage_batch(
                items=items,
                default_preset=args.preset,
                model=args.model,
            )
            print(json.dumps(summary, indent=2))
            return 0

        if args.command == "serve":
            serve_forever(host=args.host, port=args.port, router=router)
            return 0

    except (DecisionValidationError, DecisionBackendError, OSError, json.JSONDecodeError) as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 1

    return 0
