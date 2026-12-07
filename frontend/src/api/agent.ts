/**
 * Typed client of the agent API (app/, FastAPI + LLM agent).
 *
 * The browser calls it same-origin through the nginx proxy: AGENT_BASE ("/agent" by default) maps to
 * http://agent-api:8001. Override it at build time with VITE_AGENT_BASE.
 *
 * Endpoints (app/api.py, bodies in app/schemas.py):
 *   POST /v1/chat {thread_id, message} -> ChatResponse
 *   GET  /health                       -> AgentHealth
 *
 * Non-2xx answers, timeouts and network failures throw AgentError with a Spanish message for the UI.
 */

/** An LLM turn can take several seconds, more when the agent calls tools. */
export const CHAT_TIMEOUT_MS = 120_000;
export const HEALTH_TIMEOUT_MS = 8_000;

/** Limits of ChatRequest in app/schemas.py. */
export const MESSAGE_MAX_CHARS = 4000;
export const THREAD_ID_MAX_CHARS = 128;
export const THREAD_ID_PATTERN = /^[A-Za-z0-9_.:-]+$/;

const viteEnv = (import.meta as unknown as { env?: Record<string, unknown> }).env;
const envBase = typeof viteEnv?.VITE_AGENT_BASE === 'string' ? viteEnv.VITE_AGENT_BASE : undefined;

/** Base URL of the agent API, without a trailing slash. */
export const AGENT_BASE: string = (envBase ?? '/agent').replace(/\/+$/, '');

// ------------------------------------------------------------------------------------------------ types

export interface ChatRequest {
  /** 1-128 chars of [A-Za-z0-9_.:-]; reuse it to keep the agent's memory. */
  thread_id: string;
  /** 1-4000 chars. */
  message: string;
}

export interface ToolCall {
  name: string;
  args: Record<string, unknown>;
  result: unknown;
  /** "success" or "error". */
  status: string;
}

export interface ChatResponse {
  message_id: number;
  thread_id: string;
  /** ISO date-time. */
  created_at: string;
  /** "<provider>:<model>". */
  model: string;
  answer: string;
  tool_calls: ToolCall[];
  latency_ms: number;
}

export interface AgentHealth {
  status: string;
  /** "ok" | "error". */
  database: string;
  /** Status reported by the model API's /health, or "unreachable". */
  model_api: string;
}

export interface AgentRequestOptions {
  signal?: AbortSignal | undefined;
  timeoutMs?: number | undefined;
}

// ------------------------------------------------------------------------------------------------ errors

/**
 * http = the agent answered 4xx/5xx; unavailable = the proxy could not reach agent-api (502/503/504 without a JSON
 * body); timeout, aborted, network = no HTTP answer; parse = the body was not the expected JSON.
 */
export type AgentErrorKind = 'http' | 'unavailable' | 'timeout' | 'aborted' | 'network' | 'parse';

export class AgentError extends Error {
  readonly kind: AgentErrorKind;
  /** HTTP status, or 0 without an HTTP answer. */
  readonly status: number;
  readonly url: string;
  readonly raw: unknown;

  constructor(init: { kind: AgentErrorKind; status: number; message: string; url: string; raw?: unknown }) {
    super(init.message);
    this.name = 'AgentError';
    this.kind = init.kind;
    this.status = init.status;
    this.url = init.url;
    this.raw = init.raw;
  }

  /** The service itself is not reachable (as opposed to one failed answer). */
  get isUnavailable(): boolean {
    return this.kind === 'unavailable' || this.kind === 'network';
  }
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function errorFromResponse(status: number, body: unknown, url: string): AgentError {
  // FastAPI: {"detail": "..."} (HTTPException) or {"detail": [{loc, msg}]} (422).
  if (isRecord(body)) {
    const detail = body.detail;
    if (status === 422) {
      const lines = Array.isArray(detail)
        ? detail.map((d) => (isRecord(d) && typeof d.msg === 'string' ? d.msg : String(d)))
        : [];
      const suffix = lines.length ? `: ${lines.slice(0, 2).join('; ')}` : '';
      return new AgentError({ kind: 'http', status, message: `Mensaje inválido${suffix}`, url, raw: body });
    }
    if (status === 502) {
      return new AgentError({
        kind: 'http',
        status,
        message: 'El asistente no pudo responder (falló el modelo de lenguaje). Inténtalo de nuevo.',
        url,
        raw: body,
      });
    }
    if (status === 503 && typeof detail === 'string') {
      // nginx's @agent_down answer (agent-api not running) or the service reporting itself unavailable.
      return new AgentError({ kind: 'unavailable', status, message: detail, url, raw: body });
    }
    if (typeof detail === 'string') {
      return new AgentError({ kind: 'http', status, message: detail, url, raw: body });
    }
  }
  if (status === 502 || status === 503 || status === 504) {
    return new AgentError({
      kind: 'unavailable',
      status,
      message: status === 504 ? 'El asistente tardó demasiado en responder.' : 'El servicio del asistente no está en línea.',
      url,
      raw: body,
    });
  }
  if (status === 404) {
    return new AgentError({ kind: 'unavailable', status, message: 'El asistente no está configurado en este servidor.', url, raw: body });
  }
  return new AgentError({ kind: 'http', status, message: `Error del asistente (HTTP ${status}).`, url, raw: body });
}

async function request<T>(method: 'GET' | 'POST', path: string, body: unknown, opts: AgentRequestOptions, defaultTimeout: number)
  : Promise<T> {
  const url = `${AGENT_BASE}${path}`;
  const controller = new AbortController();
  let timedOut = false;
  const timer = setTimeout(() => {
    timedOut = true;
    controller.abort();
  }, opts.timeoutMs ?? defaultTimeout);
  const onAbort = () => controller.abort();
  if (opts.signal) {
    if (opts.signal.aborted) controller.abort();
    else opts.signal.addEventListener('abort', onAbort, { once: true });
  }

  try {
    let response: Response;
    try {
      response = await fetch(url, {
        method,
        headers: body === undefined ? { Accept: 'application/json' } : { Accept: 'application/json', 'Content-Type': 'application/json' },
        body: body === undefined ? null : JSON.stringify(body),
        signal: controller.signal,
      });
    } catch (e) {
      if (timedOut) throw new AgentError({ kind: 'timeout', status: 0, message: 'El asistente tardó demasiado en responder.', url, raw: e });
      if (controller.signal.aborted) throw new AgentError({ kind: 'aborted', status: 0, message: 'Solicitud cancelada.', url, raw: e });
      throw new AgentError({ kind: 'network', status: 0, message: 'Sin conexión con el asistente.', url, raw: e });
    }

    const text = await response.text();
    const isJson = (response.headers.get('content-type') ?? '').includes('json');
    let parsed: unknown = text;
    if (isJson && text) {
      try {
        parsed = JSON.parse(text);
      } catch {
        parsed = text;
      }
    }
    if (!response.ok) throw errorFromResponse(response.status, parsed, url);
    if (!isJson || !isRecord(parsed)) {
      // e.g. the SPA fallback answering index.html when /agent/ is not proxied.
      throw new AgentError({ kind: 'unavailable', status: response.status, message: 'El asistente no está configurado en este servidor.', url, raw: text });
    }
    return parsed as T;
  } catch (e) {
    if (e instanceof AgentError) throw e;
    if (timedOut) throw new AgentError({ kind: 'timeout', status: 0, message: 'El asistente tardó demasiado en responder.', url, raw: e });
    throw new AgentError({ kind: 'parse', status: 0, message: 'Respuesta inesperada del asistente.', url, raw: e });
  } finally {
    clearTimeout(timer);
    opts.signal?.removeEventListener('abort', onAbort);
  }
}

// ------------------------------------------------------------------------------------------------ calls

/** POST /v1/chat: one turn of the conversation `threadId`. */
export function chat(threadId: string, message: string, opts: AgentRequestOptions = {}): Promise<ChatResponse> {
  const body: ChatRequest = { thread_id: threadId, message: message.slice(0, MESSAGE_MAX_CHARS) };
  return request<ChatResponse>('POST', '/v1/chat', body, opts, CHAT_TIMEOUT_MS).then((r) => ({
    ...r,
    answer: typeof r.answer === 'string' ? r.answer : '',
    tool_calls: Array.isArray(r.tool_calls) ? r.tool_calls : [],
  }));
}

/** GET /health of the agent API. */
export function health(opts: AgentRequestOptions = {}): Promise<AgentHealth> {
  return request<AgentHealth>('GET', '/health', undefined, opts, HEALTH_TIMEOUT_MS);
}

/** A new thread id that matches THREAD_ID_PATTERN ("web-" + 24 hex chars). */
export function newThreadId(): string {
  const bytes = new Uint8Array(12);
  globalThis.crypto.getRandomValues(bytes);
  return `web-${Array.from(bytes, (b) => b.toString(16).padStart(2, '0')).join('')}`;
}

export const agentApi = { chat, health, newThreadId };
