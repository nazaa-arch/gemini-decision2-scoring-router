"use client";

import { useState } from "react";
import {
  fetchMetrics,
  routeViaMicroservice
} from "@/lib/decisionRouter";
import type {
  PresetName,
  RouterMetricsSnapshot,
  RoutingDecision
} from "@/lib/types";

const SAMPLE_INPUTS: Record<PresetName, string[]> = {
  ticket_triage: [
    "The ceramic mug I ordered arrived completely cracked and shattered in the box.",
    "We were double-charged $49.00 on our last invoice and need a refund.",
    "Urgent: SSO login returns HTTP 500 for all enterprise users in production."
  ],
  alert_triage: [
    "P0 Sev1: primary checkout-api unreachable across us-east-1, 100% outage.",
    "P1 Sev2: elevated 502 error spike and degraded p95 latency on payment-worker.",
    "Informational: scheduled backup job completed healthy with zero warnings."
  ],
  intent_routing: [
    "What are your weekend customer support hours?",
    "Can you help debug a TypeScript 500 error in our webhook API handler?",
    "Design a multi-region failover architecture with strict compliance tradeoffs."
  ]
};

export default function DecisionRouterDashboard() {
  const [preset, setPreset] = useState<PresetName>("ticket_triage");
  const [inputText, setInputText] = useState<string>(SAMPLE_INPUTS.ticket_triage[0]);
  const [loading, setLoading] = useState<boolean>(false);
  const [source, setSource] = useState<"microservice" | "browser-fallback" | null>(null);
  const [decision, setDecision] = useState<RoutingDecision | null>(null);
  const [metrics, setMetrics] = useState<RouterMetricsSnapshot | null>(null);

  async function handleEvaluate() {
    if (!inputText.trim()) return;
    setLoading(true);
    try {
      const res = await routeViaMicroservice(inputText, preset);
      setDecision(res.result);
      setSource(res.source);
      if (res.source === "microservice") {
        const m = await fetchMetrics();
        if (m) setMetrics(m);
      }
    } finally {
      setLoading(false);
    }
  }

  function handlePresetChange(nextPreset: PresetName) {
    setPreset(nextPreset);
    setInputText(SAMPLE_INPUTS[nextPreset][0]);
  }

  return (
    <main className="container">
      <header style={{ marginBottom: "1.5rem" }}>
        <div style={{ display: "flex", gap: "0.5rem", flexWrap: "wrap", marginBottom: "0.75rem" }}>
          <span className="badge">Gemini Decision 2</span>
          <span className="badge">120–170 ms Target</span>
          <span className="badge">$0.00 Output Tokens</span>
        </div>
        <h1 style={{ margin: "0 0 0.4rem", fontSize: "1.85rem" }}>
          Scoring &amp; Intent-Routing Console
        </h1>
        <p style={{ margin: 0, color: "var(--muted)", maxWidth: "70ch" }}>
          Evaluate closed-ended <code>noul</code>, <code>choice</code>, and <code>score</code>{" "}
          probabilities and inspect deterministic threshold routing across support tickets, SRE alerts,
          and model-tier selection.
        </p>
      </header>

      <section className="card" style={{ marginBottom: "1.25rem" }}>
        <div style={{ display: "flex", gap: "0.5rem", flexWrap: "wrap", marginBottom: "1rem" }}>
          {(["ticket_triage", "alert_triage", "intent_routing"] as PresetName[]).map((name) => (
            <button
              key={name}
              type="button"
              className={`btn ${preset === name ? "btn-primary" : ""}`}
              onClick={() => handlePresetChange(name)}
            >
              {name}
            </button>
          ))}
        </div>

        <label
          htmlFor="decision-input"
          style={{ display: "block", fontSize: "0.85rem", color: "var(--muted)", marginBottom: "0.4rem" }}
        >
          Input Payload
        </label>
        <textarea
          id="decision-input"
          rows={4}
          value={inputText}
          onChange={(e) => setInputText(e.target.value)}
          style={{
            width: "100%",
            padding: "0.75rem",
            borderRadius: "8px",
            border: "1px solid var(--panel-border)",
            background: "#0b0f17",
            color: "var(--text)",
            fontFamily: "inherit",
            fontSize: "0.95rem",
            marginBottom: "0.75rem"
          }}
        />

        <div style={{ display: "flex", gap: "0.5rem", flexWrap: "wrap", alignItems: "center" }}>
          <button
            type="button"
            className="btn btn-primary"
            onClick={handleEvaluate}
            disabled={loading || !inputText.trim()}
          >
            {loading ? "Scoring..." : "Score & Route"}
          </button>
          {SAMPLE_INPUTS[preset].map((sample, idx) => (
            <button
              key={idx}
              type="button"
              className="btn"
              onClick={() => setInputText(sample)}
            >
              Sample {idx + 1}
            </button>
          ))}
        </div>
      </section>

      {decision && (
        <section
          style={{
            display: "grid",
            gridTemplateColumns: "repeat(auto-fit, minmax(300px, 1fr))",
            gap: "1rem",
            marginBottom: "1.25rem"
          }}
        >
          <div className="card">
            <h2 style={{ margin: "0 0 0.75rem", fontSize: "1.1rem" }}>Routing Decision</h2>
            <dl style={{ display: "grid", gridTemplateColumns: "140px 1fr", rowGap: "0.5rem", margin: 0 }}>
              <dt style={{ color: "var(--muted)" }}>Target Queue</dt>
              <dd style={{ margin: 0, fontWeight: 700, color: "var(--success)" }}>
                {decision.target_queue}
              </dd>
              <dt style={{ color: "var(--muted)" }}>Target Model</dt>
              <dd style={{ margin: 0 }}>{decision.target_model}</dd>
              <dt style={{ color: "var(--muted)" }}>Matched Rule</dt>
              <dd style={{ margin: 0 }}>{decision.matched_rule ?? "fallback"}</dd>
              <dt style={{ color: "var(--muted)" }}>Confidence</dt>
              <dd style={{ margin: 0 }}>{(decision.confidence * 100).toFixed(1)}%</dd>
              <dt style={{ color: "var(--muted)" }}>Escalated</dt>
              <dd style={{ margin: 0 }}>{decision.escalated ? "Yes" : "No"}</dd>
              <dt style={{ color: "var(--muted)" }}>Latency / Cost</dt>
              <dd style={{ margin: 0 }}>
                {decision.decision.latency_ms.toFixed(2)} ms &middot; $
                {decision.decision.cost_usd.toFixed(6)} ($0 output)
              </dd>
              <dt style={{ color: "var(--muted)" }}>Source</dt>
              <dd style={{ margin: 0 }}>{source}</dd>
            </dl>
          </div>

          <div className="card">
            <h2 style={{ margin: "0 0 0.75rem", fontSize: "1.1rem" }}>Calibrated Probabilities</h2>
            {Object.values(decision.decision.answers).map((ans) => (
              <div
                key={ans.key}
                style={{
                  paddingBottom: "0.75rem",
                  marginBottom: "0.75rem",
                  borderBottom: "1px solid var(--panel-border)"
                }}
              >
                <div style={{ display: "flex", justifyContent: "space-between", marginBottom: "0.35rem" }}>
                  <strong>
                    {ans.key} <span style={{ color: "var(--muted)", fontWeight: 400 }}>({ans.type})</span>
                  </strong>
                  <span>conf: {(ans.confidence * 100).toFixed(1)}%</span>
                </div>
                {ans.type === "noul" && ans.noul !== undefined && (
                  <div style={{ fontSize: "0.9rem", color: "var(--accent)" }}>
                    P(yes) = {(ans.noul * 100).toFixed(1)}%
                  </div>
                )}
                {ans.probabilities && (
                  <div style={{ display: "flex", flexDirection: "column", gap: "0.3rem" }}>
                    {Object.entries(ans.probabilities).map(([opt, prob]) => (
                      <div key={opt} style={{ fontSize: "0.85rem" }}>
                        <div style={{ display: "flex", justifyContent: "space-between" }}>
                          <span>{opt}</span>
                          <span>{(prob * 100).toFixed(1)}%</span>
                        </div>
                        <div
                          style={{
                            height: "6px",
                            borderRadius: "4px",
                            background: "#1e293b",
                            overflow: "hidden"
                          }}
                        >
                          <div
                            style={{
                              width: `${Math.round(prob * 100)}%`,
                              height: "100%",
                              background: opt === ans.choice ? "var(--success)" : "var(--accent)"
                            }}
                          />
                        </div>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            ))}
          </div>
        </section>
      )}

      {metrics && (
        <section className="card">
          <h2 style={{ margin: "0 0 0.5rem", fontSize: "1.05rem" }}>Live Microservice Telemetry</h2>
          <p style={{ margin: 0, color: "var(--muted)", fontSize: "0.9rem" }}>
            Requests: {metrics.total_requests} &middot; Escalation Rate:{" "}
            {(metrics.escalation_rate * 100).toFixed(1)}% &middot; Avg Latency:{" "}
            {metrics.latency_ms.avg} ms (p95: {metrics.latency_ms.p95} ms) &middot; Output Tokens:{" "}
            {metrics.total_output_tokens}
          </p>
        </section>
      )}
    </main>
  );
}
