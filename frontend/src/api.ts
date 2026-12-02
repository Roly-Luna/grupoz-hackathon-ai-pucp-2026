export type ModelInfo = {
  name: string;
  version: string;
  description: string;
  variables: Record<string, string>;
  grid: { rows: number; cols: number };
  evaluation_hours_utc: number[];
  available_from: string;
  available_to: string;
  max_times_per_request: number;
};

export type Health = {
  status: string;
  database?: string;
  model_api?: string;
};

export type Prediction = {
  id: string;
  valid_time: string;
  row: number;
  col: number;
  RH: number;
  T: number;
  U: number;
  V: number;
};

export type PredictionResponse = {
  prediction_id: string;
  created_at: string;
  model: { name: string; version: string };
  units: Record<string, string>;
  count: number;
  predictions: Prediction[];
};

export type Message = {
  role: "user" | "assistant";
  content: string;
  createdAt: string;
};

const modelBase = import.meta.env.VITE_MODEL_API_URL || "/api/model";
const agentBase = import.meta.env.VITE_AGENT_API_URL || "/api/agent";

async function request<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    ...init,
    headers: {
      Accept: "application/json",
      ...(init?.body ? { "Content-Type": "application/json" } : {}),
      ...init?.headers,
    },
  });

  if (!res.ok) {
    let message = "Error HTTP " + res.status;

    try {
      const body = await res.json();
      message =
        typeof body.detail === "string"
          ? body.detail
          : body.detail?.message || body.message || message;
    } catch {
      // La respuesta puede no contener JSON.
    }

    throw new Error(message);
  }

  return res.json() as Promise<T>;
}

export const api = {
  modelHealth: () => request<Health>(modelBase + "/health"),
  agentHealth: () => request<Health>(agentBase + "/health"),
  modelInfo: () => request<ModelInfo>(modelBase + "/v1/model"),
  predict: (times: string[], row: number, col: number) =>
    request<PredictionResponse>(modelBase + "/v1/predictions", {
      method: "POST",
      body: JSON.stringify({
        valid_times: times,
        cells: [{ row, col }],
      }),
    }),
  chat: (thread: string, message: string) =>
    request<{ answer: string; created_at: string }>(agentBase + "/v1/chat", {
      method: "POST",
      body: JSON.stringify({ thread_id: thread, message }),
    }),
};
