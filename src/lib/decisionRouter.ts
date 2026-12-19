import type {
  DecisionAnswer,
  PresetName,
  RouterMetricsSnapshot,
  RoutingDecision
} from "./types";

const DEFAULT_API_BASE =
  process.env.NEXT_PUBLIC_ROUTER_API_URL ?? "http://127.0.0.1:8080";

const STOPWORDS = new Set([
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
  "with"
]);

const PRIORS: Record<string, string[]> = {
  billing: ["invoice", "refund", "charge", "charged", "payment", "card", "subscription", "overcharged"],
  replacements: ["damaged", "cracked", "broken", "missing", "wrong", "defective", "shattered"],
  technical: ["error", "500", "502", "503", "timeout", "crash", "bug", "latency", "outage", "api", "sso"],
  security: ["breach", "unauthorized", "exploit", "leak", "phishing", "compromised", "credential", "ddos"],
  critical: ["p0", "sev1", "outage", "down", "unreachable", "breach", "loss", "production", "critical"],
  high: ["degraded", "spike", "p1", "sev2", "failing", "errors", "elevated", "urgent"],
  medium: ["warning", "slow", "retry", "intermittent", "p2", "sev3", "lag"],
  low: ["info", "minor", "cosmetic", "typo", "p3", "healthy", "question"],
  fast_lookup: ["what", "how", "hours", "status", "faq", "price", "definition"],
  code_action: ["api", "sql", "python", "typescript", "bug", "stacktrace", "500", "debug"],
  billing_ops: ["refund", "invoice", "payment", "upgrade", "billing", "card"],
  complex_reasoning: ["architecture", "tradeoff", "migration", "design", "policy", "compliance"]
};

function tokenize(text: string): string[] {
  return (text.toLowerCase().match(/[a-z0-9]+/g) ?? []).filter(
    (token) => !STOPWORDS.has(token)
  );
}

function softmax(logits: number[], temperature = 0.75): number[] {
  const t = Math.max(0.05, temperature);
  const scaled = logits.map((x) => x / t);
  const maxLogit = Math.max(...scaled);
  const exps = scaled.map((x) => Math.exp(x - maxLogit));
  const sum = exps.reduce((acc, v) => acc + v, 0);
  return exps.map((v) => v / sum);
}

function scoreOptions(
  tokens: string[],
  options: Record<string, string>
): { choice: string; confidence: number; probabilities: Record<string, number> } {
  const tokenSet = new Set(tokens);
  const keys = Object.keys(options).sort();
  const logits = keys.map((key) => {
    const descTokens = new Set(tokenize(`${key} ${options[key]}`));
    const priorTokens = new Set(PRIORS[key] ?? []);
    let overlap = 0;
    for (const tok of tokenSet) {
      if (descTokens.has(tok)) overlap += 1.35;
      if (priorTokens.has(tok)) overlap += 0.9;
    }
    const basePrior = key === "general" || key === "other" ? 0.25 : 0;
    return basePrior + overlap;
  });

  const probs = softmax(logits);
  const probMap: Record<string, number> = {};
  keys.forEach((key, idx) => {
    probMap[key] = Number(probs[idx].toFixed(4));
  });

  let bestKey = keys[0];
  for (const key of keys) {
    if (probMap[key] > probMap[bestKey]) bestKey = key;
  }
  return { choice: bestKey, confidence: probMap[bestKey], probabilities: probMap };
}

/**
 * Mirrors the Python LocalCalibrationBackend & preset routing logic so the UI
 * remains responsive even when the Python HTTP server is not running locally.
 */
export function evaluateLocally(
  input: string,
  preset: PresetName = "ticket_triage"
): RoutingDecision {
  const started = performance.now();
  const tokens = tokenize(input);
  const inputTokens = Math.max(1, Math.ceil(input.length / 4));

  const answers: Record<string, DecisionAnswer> = {};
  let targetQueue = "human_triage";
  let targetModel = "gemini-2.5-pro";
  let matchedRule: string | null = null;
  let escalated = true;

  if (preset === "ticket_triage") {
    const queueScored = scoreOptions(tokens, {
      billing: "Payment invoice charge refund subscription",
      replacements: "Damaged cracked defective missing wrong shipped item",
      technical: "API error 500 login SSO bug outage latency",
      security: "Unauthorized breach phishing credential leak",
      general: "Product question feedback account inquiry"
    });
    const urgentHits = tokens.filter((t) =>
      ["outage", "down", "breach", "critical", "urgent", "immediately", "production"].includes(t)
    ).length;
    const pUrgent = Math.min(0.99, Math.max(0.01, 1 / (1 + Math.exp(-(-0.4 + urgentHits * 1.1)))));

    answers.queue = {
      key: "queue",
      type: "choice",
      confidence: queueScored.confidence,
      choice: queueScored.choice,
      probabilities: queueScored.probabilities
    };
    answers.is_urgent = {
      key: "is_urgent",
      type: "noul",
      confidence: Math.max(pUrgent, 1 - pUrgent),
      noul: Number(pUrgent.toFixed(4))
    };

    const queueMap: Record<string, { queue: string; model: string; rule: string }> = {
      security: { queue: "secops_oncall", model: "gemini-2.5-pro", rule: "security_fast_track" },
      billing: { queue: "billing_support", model: "gemini-2.5-flash", rule: "billing_desk" },
      replacements: { queue: "fulfillment_replacements", model: "gemini-2.5-flash", rule: "replacements_desk" },
      technical: { queue: "tech_support_l1", model: "gemini-2.5-flash", rule: "technical_support" },
      general: { queue: "self_service_bot", model: "gemini-2.5-flash-lite", rule: "general_faq_bot" }
    };

    if (pUrgent >= 0.65 && queueScored.choice !== "security") {
      targetQueue = "tier2_incident";
      targetModel = "gemini-2.5-pro";
      matchedRule = "urgent_escalation";
      escalated = false;
    } else if (queueScored.confidence >= 0.3) {
      const selected = queueMap[queueScored.choice];
      targetQueue = selected.queue;
      targetModel = selected.model;
      matchedRule = selected.rule;
      escalated = false;
    }
  } else if (preset === "alert_triage") {
    const sev = scoreOptions(tokens, {
      critical: "P0 Sev1 production outage data loss unreachable breach",
      high: "P1 Sev2 degraded latency 5xx spike failing",
      medium: "P2 Sev3 intermittent warning retry lag",
      low: "Informational healthy recovery notice"
    });
    answers.severity = {
      key: "severity",
      type: "choice",
      confidence: sev.confidence,
      choice: sev.choice,
      probabilities: sev.probabilities
    };
    const sevMap: Record<string, { queue: string; model: string; rule: string }> = {
      critical: { queue: "pagerduty_sev1", model: "gemini-2.5-pro", rule: "page_oncall_p0" },
      high: { queue: "sre_urgent_channel", model: "gemini-2.5-flash", rule: "slack_oncall_p1" },
      medium: { queue: "sre_backlog", model: "gemini-2.5-flash-lite", rule: "ticket_backlog_p2" },
      low: { queue: "observability_archive", model: "none", rule: "auto_archive_info" }
    };
    const selected = sevMap[sev.choice];
    targetQueue = selected.queue;
    targetModel = selected.model;
    matchedRule = selected.rule;
    escalated = false;
  } else {
    const intent = scoreOptions(tokens, {
      fast_lookup: "Simple factual lookup FAQ hours status",
      code_action: "Debugging API SQL query Python TypeScript error",
      billing_ops: "Refund invoice payment upgrade card",
      complex_reasoning: "Architecture design tradeoff migration compliance"
    });
    answers.intent = {
      key: "intent",
      type: "choice",
      confidence: intent.confidence,
      choice: intent.choice,
      probabilities: intent.probabilities
    };
    const intentMap: Record<string, { queue: string; model: string; rule: string }> = {
      fast_lookup: { queue: "edge_cache_responder", model: "gemini-2.5-flash-lite", rule: "fast_tier_lookup" },
      code_action: { queue: "devtools_agent", model: "gemini-2.5-flash", rule: "code_specialist" },
      billing_ops: { queue: "billing_workflow", model: "gemini-2.5-flash", rule: "billing_specialist" },
      complex_reasoning: { queue: "architect_agent", model: "gemini-2.5-pro", rule: "reasoning_tier" }
    };
    const selected = intentMap[intent.choice];
    targetQueue = selected.queue;
    targetModel = selected.model;
    matchedRule = selected.rule;
    escalated = false;
  }

  const primaryConf = Math.max(...Object.values(answers).map((a) => a.confidence));
  const latencyMs = Math.max(0.2, Number((performance.now() - started).toFixed(2)));

  return {
    policy_name: preset,
    target_queue: targetQueue,
    target_model: targetModel,
    matched_rule: matchedRule,
    escalated,
    confidence: primaryConf,
    reasons: [`[browser-fallback] Evaluated locally via ${preset} policy.`],
    decision: {
      model: "gemini-decision-2",
      backend: "ts-local-fallback",
      latency_ms: latencyMs,
      cost_usd: Number(((inputTokens / 1_000_000) * 0.075).toFixed(8)),
      usage: {
        input_text_tokens: inputTokens,
        input_image_tokens: 0,
        input_audio_tokens: 0,
        total_input_tokens: inputTokens,
        output_tokens: 0
      },
      answers
    }
  };
}

export async function routeViaMicroservice(
  input: string,
  preset: PresetName,
  apiBase: string = DEFAULT_API_BASE
): Promise<{ result: RoutingDecision; source: "microservice" | "browser-fallback" }> {
  try {
    const res = await fetch(`${apiBase}/v1/route`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ input, preset, model: "gemini-decision-2" })
    });
    if (!res.ok) {
      throw new Error(`HTTP ${res.status}`);
    }
    const data = (await res.json()) as RoutingDecision;
    return { result: data, source: "microservice" };
  } catch {
    return { result: evaluateLocally(input, preset), source: "browser-fallback" };
  }
}

export async function fetchMetrics(
  apiBase: string = DEFAULT_API_BASE
): Promise<RouterMetricsSnapshot | null> {
  try {
    const res = await fetch(`${apiBase}/metrics`, { cache: "no-store" });
    if (!res.ok) return null;
    return (await res.json()) as RouterMetricsSnapshot;
  } catch {
    return null;
  }
}
