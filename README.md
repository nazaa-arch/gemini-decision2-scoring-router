# Gemini Decision 2 Scoring & Routing Microservice

[![CI](https://github.com/nazaa-arch/gemini-decision2-scoring-router/actions/workflows/ci.yml/badge.svg)](https://github.com/nazaa-arch/gemini-decision2-scoring-router/actions/workflows/ci.yml) ![Update](https://img.shields.io/badge/label-update%20%7C%202026--12--19-2ea44f) ![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)

Low-latency **Python (FastAPI / stdlib HTTP)** + **TypeScript (Next.js)** scoring and intent-routing microservice modeled for **Gemini Decision 2** calibrated probability routing (`120–170 ms` target latency, `$0` output token cost).

Built for high-volume ticket classification, operational alert triage, and cost-aware LLM tier routing—while running completely offline out-of-the-box with zero required `pip` installs.

---

## Key Features

- **Closed-Ended Decision Primitives**:
  - `noul` — calibrated yes/no probability in `[0.01, 0.99]`
  - `choice` — multi-class probability distribution across `2–255` options
  - `score` — ordered rubric rating (`0..N-1`) with probability-weighted expected score
- **Zero-Dependency Core + Optional FastAPI**:
  - Core engine, CLI, and `ThreadingHTTPServer` microservice use **Python standard library only**.
  - Drop-in FastAPI ASGI wrapper (`gemini_decision2_router.fastapi_app:app`) included for production `uvicorn` deployments.
- **Dual Backends**:
  - `LocalCalibrationBackend`: Deterministic, calibrated local probability engine for instant dev/CI and zero-cost pre-filtering.
  - `GeminiDecisionsRestBackend`: Native `urllib.request` client for Google's `/v1beta/decisions` endpoint (`GEMINI_API_KEY`) tracking `$0.00` output tokens.
- **Deterministic Threshold Routing & Escalation**:
  - Priority-ordered `RouteRule` evaluation (`min_confidence`, `expected_choice`, `min_noul_prob`, `min_score`) with automatic fallback escalation to human queues or stronger models (`gemini-2.5-pro`).
- **Built-in Presets**:
  - `ticket_triage`, `alert_triage`, and `intent_routing`.
- **Next.js / TypeScript Console**:
  - Interactive scoring & probability-bar dashboard (`src/app/page.tsx`) with typed client (`src/lib/decisionRouter.ts`) and automatic browser fallback.

---

## Architecture

```text
  Client / Webhook / Next.js Console (src/app/page.tsx)
                         │
                         ▼
         HTTP Microservice (:8080 / FastAPI :8000)
     POST /v1/route | /v1/decisions/evaluate | /v1/triage/batch
                         │
                         ▼
                DecisionRouter Engine
     ┌───────────────────┴───────────────────┐
     ▼                                       ▼
LocalCalibrationBackend        GeminiDecisionsRestBackend
(Zero-dep stdlib calibrator)   (POST /v1beta/decisions, $0 output)
     │                                       │
     └───────────────────┬───────────────────┘
                         ▼
          RoutingPolicy & RouteRule Evaluator
    (Confidence thresholds, PII/Urgency guards, Fallbacks)
                         │
                         ▼
       Target Queue / Model Tier + Latency Telemetry
```

---

## Project Structure

```text
gemini-decision2-scoring-router/
├── gemini_decision2_router/
│   ├── __init__.py
│   ├── __main__.py        # `python -m gemini_decision2_router` entrypoint
│   ├── models.py          # DecisionQuestion, DecisionAnswer, RouteRule, RoutingPolicy
│   ├── backends.py        # LocalCalibrationBackend & GeminiDecisionsRestBackend
│   ├── presets.py         # ticket_triage, alert_triage, intent_routing presets
│   ├── router.py          # DecisionRouter & thread-safe MetricsTracker
│   ├── server.py          # Zero-dependency ThreadingHTTPServer microservice
│   ├── fastapi_app.py     # Optional FastAPI ASGI app
│   └── cli.py             # CLI commands: route, evaluate, triage-batch, serve
├── src/
│   ├── app/               # Next.js App Router dashboard UI
│   └── lib/               # TypeScript client & mirrored local fallback
├── samples/
│   ├── events.json        # Sample batch tickets, alerts, and prompts
│   └── questions.json     # Sample multi-question decision schema
├── tests/                 # Comprehensive Python unittest suite
├── package.json
├── tsconfig.json
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

---

## Installation & Quickstart

### 1. Python Core & CLI (Zero `pip install` required)

Requires **Python 3.11+**.

```bash
# Route a single support ticket
python -m gemini_decision2_router route --preset ticket_triage --text "The ceramic mug arrived cracked."

# Evaluate raw noul/choice/score questions
python -m gemini_decision2_router evaluate --text "My mug arrived cracked" --questions-file samples/questions.json

# Batch-triage tickets and alerts
python -m gemini_decision2_router triage-batch --input-file samples/events.json

# Start the zero-dependency HTTP microservice on port 8080
python -m gemini_decision2_router serve --host 127.0.0.1 --port 8080
```

### 2. Using the Live Gemini Decisions API

Set `GEMINI_API_KEY` and pass `--live`:

```bash
export GEMINI_API_KEY="your-api-key"
python -m gemini_decision2_router --live --model gemini-decision-2 route \
  --preset alert_triage \
  --text "P0 Sev1: checkout-api returning 100% 503 errors in us-east-1"
```

### 3. Optional FastAPI + Uvicorn Deployment

```bash
pip install fastapi uvicorn
uvicorn gemini_decision2_router.fastapi_app:app --host 0.0.0.0 --port 8000
```

### 4. TypeScript / Next.js Dashboard

```bash
npm install
npm run dev
```

Open `http://localhost:3000`. By default the UI calls `NEXT_PUBLIC_ROUTER_API_URL` (defaults to `http://127.0.0.1:8080`) and seamlessly falls back to its mirrored TypeScript evaluator if the backend is offline.

---

## HTTP API Examples

### Route a Ticket (`POST /v1/route`)

```bash
curl -X POST http://127.0.0.1:8080/v1/route \
  -H "Content-Type: application/json" \
  -d '{
    "preset": "ticket_triage",
    "input": "We were double charged $49.00 on our last invoice."
  }'
```

### Batch Triage (`POST /v1/triage/batch`)

```bash
curl -X POST http://127.0.0.1:8080/v1/triage/batch \
  -H "Content-Type: application/json" \
  -d '{
    "preset": "alert_triage",
    "items": [
      {"id": "A-1", "text": "P0 Sev1 production database unreachable"},
      {"id": "A-2", "text": "Informational: nightly backup healthy"}
    ]
  }'
```

### Telemetry (`GET /metrics`)

Returns request counts, escalation rate, `$0` output token verification, total input cost, and `avg`/`p50`/`p95` latency in milliseconds.

---

## Running Tests

```bash
python -m unittest discover -s tests -v
```

---

## License

MIT License — Copyright (c) 2026 Muhammad Naza Firmansyah. See [LICENSE](LICENSE).
