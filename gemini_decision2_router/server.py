"""Zero-dependency HTTP microservice server for Gemini Decision 2 routing."""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from typing import Any

from .backends import DEFAULT_MODEL, DecisionBackendError
from .models import DecisionValidationError
from .router import DecisionRouter, create_default_router, parse_policy_dict, parse_questions_dict


def _make_handler(router: DecisionRouter) -> type[BaseHTTPRequestHandler]:
    class DecisionHTTPHandler(BaseHTTPRequestHandler):
        server_version = "GeminiDecision2Router/0.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            # Silence noisy default stderr logging during unit tests / programmatic runs.
            return

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
            self.end_headers()
            self.wfile.write(body)

        def _read_json_body(self) -> dict[str, Any]:
            length_hdr = self.headers.get("Content-Length", "0")
            try:
                length = int(length_hdr)
            except ValueError as exc:
                raise DecisionValidationError("Invalid Content-Length header.") from exc
            if length <= 0 or length > 2_000_000:
                raise DecisionValidationError("Request body must be between 1 and 2,000,000 bytes.")
            raw = self.rfile.read(length)
            try:
                data = json.loads(raw.decode("utf-8"))
            except json.JSONDecodeError as exc:
                raise DecisionValidationError(f"Malformed JSON body: {exc.msg}") from exc
            if not isinstance(data, dict):
                raise DecisionValidationError("JSON body must be an object.")
            return data

        def do_OPTIONS(self) -> None:  # noqa: N802
            self.send_response(HTTPStatus.NO_CONTENT)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
            self.end_headers()

        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path == "/health":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "status": "ok",
                        "model": router.default_model,
                        "presets": sorted(router.presets.keys()),
                    },
                )
                return
            if path == "/metrics":
                self._send_json(HTTPStatus.OK, router.metrics.snapshot())
                return
            if path == "/presets":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "presets": [
                            {
                                "name": p.name,
                                "description": p.description,
                                "questions": {
                                    qk: qv.to_api_dict() for qk, qv in p.questions.items()
                                },
                                "fallback_queue": p.policy.fallback_queue,
                                "fallback_model": p.policy.fallback_model,
                            }
                            for p in router.presets.values()
                        ]
                    },
                )
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": {"code": "not_found", "message": f"Unknown route {path}"}})

        def do_POST(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            try:
                body = self._read_json_body()
                model = str(body.get("model", DEFAULT_MODEL))

                if path == "/v1/decisions/evaluate":
                    text_input = str(body.get("input", ""))
                    questions = parse_questions_dict(body.get("questions", {}))
                    res = router.evaluate_only(text_input=text_input, questions=questions, model=model)
                    self._send_json(HTTPStatus.OK, res.to_dict())
                    return

                if path == "/v1/route":
                    text_input = str(body.get("input", ""))
                    preset_name = body.get("preset")
                    if preset_name:
                        decision = router.route_with_preset(
                            text_input=text_input,
                            preset_name=str(preset_name),
                            model=model,
                        )
                    else:
                        questions = parse_questions_dict(body.get("questions", {}))
                        policy = parse_policy_dict(body.get("policy", {}))
                        decision = router.route(
                            text_input=text_input,
                            questions=questions,
                            policy=policy,
                            model=model,
                        )
                    self._send_json(HTTPStatus.OK, decision.to_dict())
                    return

                if path == "/v1/triage/batch":
                    items = body.get("items", [])
                    preset_name = str(body.get("preset", "ticket_triage"))
                    summary = router.triage_batch(
                        items=items,
                        default_preset=preset_name,
                        model=model,
                    )
                    self._send_json(HTTPStatus.OK, summary)
                    return

                self._send_json(
                    HTTPStatus.NOT_FOUND,
                    {"error": {"code": "not_found", "message": f"Unknown route {path}"}},
                )
            except DecisionValidationError as exc:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": {"code": "validation_error", "message": str(exc)}},
                )
            except DecisionBackendError as exc:
                self._send_json(
                    exc.status_code,
                    {"error": {"code": exc.code, "message": str(exc)}},
                )

    return DecisionHTTPHandler


def create_http_server(
    host: str = "127.0.0.1",
    port: int = 8080,
    router: DecisionRouter | None = None,
) -> ThreadingHTTPServer:
    """Instantiate a ThreadingHTTPServer bound to host:port."""
    active_router = router or create_default_router()
    handler_cls = _make_handler(active_router)
    return ThreadingHTTPServer((host, port), handler_cls)


def serve_forever(
    host: str = "127.0.0.1",
    port: int = 8080,
    router: DecisionRouter | None = None,
) -> None:
    """Start the HTTP microservice and block until interrupted."""
    server = create_http_server(host=host, port=port, router=router)
    actual_host, actual_port = server.server_address[:2]
    print(f"Gemini Decision 2 Router listening on http://{actual_host}:{actual_port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
