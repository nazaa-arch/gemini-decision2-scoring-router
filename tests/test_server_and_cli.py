"""Integration tests for the zero-dependency HTTP server and CLI."""

import json
from pathlib import Path
import tempfile
import threading
import unittest
import urllib.error
import urllib.request

from gemini_decision2_router.cli import main as cli_main
from gemini_decision2_router.server import create_http_server


class TestServerAndCLI(unittest.TestCase):
    def setUp(self) -> None:
        self.server = create_http_server(host="127.0.0.1", port=0)
        self.port = self.server.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2.0)

    def _request(self, method: str, path: str, body: dict | None = None) -> tuple[int, dict]:
        data = json.dumps(body).encode("utf-8") if body is not None else None
        headers = {"Content-Type": "application/json"} if body is not None else {}
        req = urllib.request.Request(f"{self.base_url}{path}", data=data, method=method, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=3.0) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read().decode("utf-8"))

    def test_health_presets_and_metrics_endpoints(self) -> None:
        status, health = self._request("GET", "/health")
        self.assertEqual(status, 200)
        self.assertEqual(health["status"], "ok")
        self.assertIn("ticket_triage", health["presets"])

        status_p, presets = self._request("GET", "/presets")
        self.assertEqual(status_p, 200)
        self.assertEqual(len(presets["presets"]), 3)

        status_r, routed = self._request(
            "POST",
            "/v1/route",
            {"input": "Double charged on invoice, need refund.", "preset": "ticket_triage"},
        )
        self.assertEqual(status_r, 200)
        self.assertEqual(routed["target_queue"], "billing_support")

        status_m, metrics = self._request("GET", "/metrics")
        self.assertEqual(status_m, 200)
        self.assertEqual(metrics["total_requests"], 1)
        self.assertEqual(metrics["total_output_tokens"], 0)

    def test_evaluate_and_batch_and_error_handling(self) -> None:
        status_e, eval_res = self._request(
            "POST",
            "/v1/decisions/evaluate",
            {
                "input": "Our API returns 500 timeout errors.",
                "questions": {
                    "is_bug": {"type": "noul", "instructions": "Is this a bug or API error?"}
                },
            },
        )
        self.assertEqual(status_e, 200)
        self.assertIn("is_bug", eval_res["answers"])

        status_b, batch_res = self._request(
            "POST",
            "/v1/triage/batch",
            {
                "preset": "alert_triage",
                "items": [
                    {"id": "A1", "text": "P0 Sev1 production outage!"},
                    {"id": "A2", "text": "Informational healthy backup check."},
                ],
            },
        )
        self.assertEqual(status_b, 200)
        self.assertEqual(batch_res["count"], 2)

        status_bad, err = self._request("POST", "/v1/route", {"input": "", "preset": "ticket_triage"})
        self.assertEqual(status_bad, 400)
        self.assertEqual(err["error"]["code"], "validation_error")

    def test_cli_route_evaluate_and_batch(self) -> None:
        rc = cli_main(["route", "--preset", "ticket_triage", "--text", "Item arrived cracked"])
        self.assertEqual(rc, 0)

        with tempfile.TemporaryDirectory() as tmpdir:
            q_path = Path(tmpdir) / "questions.json"
            q_path.write_text(
                json.dumps({"urgent": {"type": "noul", "instructions": "Is it urgent?"}}),
                encoding="utf-8",
            )
            rc_eval = cli_main(["evaluate", "--text", "Urgent outage!", "--questions-file", str(q_path)])
            self.assertEqual(rc_eval, 0)

            b_path = Path(tmpdir) / "batch.json"
            b_path.write_text(
                json.dumps([{"id": "1", "text": "Refund invoice #99"}]),
                encoding="utf-8",
            )
            rc_batch = cli_main(["triage-batch", "--input-file", str(b_path)])
            self.assertEqual(rc_batch, 0)


if __name__ == "__main__":
    unittest.main()
