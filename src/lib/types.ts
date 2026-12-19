export type QuestionType = "noul" | "choice" | "score";

export type PresetName = "ticket_triage" | "alert_triage" | "intent_routing";

export interface DecisionAnswer {
  key: string;
  type: QuestionType;
  confidence: number;
  noul?: number;
  choice?: string;
  score?: number;
  probabilities?: Record<string, number>;
}

export interface UsageStats {
  input_text_tokens: number;
  input_image_tokens: number;
  input_audio_tokens: number;
  total_input_tokens: number;
  output_tokens: number;
}

export interface DecisionResponse {
  model: string;
  backend: string;
  latency_ms: number;
  cost_usd: number;
  usage: UsageStats;
  answers: Record<string, DecisionAnswer>;
}

export interface RoutingDecision {
  policy_name: string;
  target_queue: string;
  target_model: string;
  matched_rule: string | null;
  escalated: boolean;
  confidence: number;
  reasons: string[];
  decision: DecisionResponse;
}

export interface RouterMetricsSnapshot {
  total_requests: number;
  total_escalations: number;
  escalation_rate: number;
  total_input_tokens: number;
  total_output_tokens: number;
  total_cost_usd: number;
  latency_ms: {
    avg: number;
    p50: number;
    p95: number;
  };
  queue_counts: Record<string, number>;
}
