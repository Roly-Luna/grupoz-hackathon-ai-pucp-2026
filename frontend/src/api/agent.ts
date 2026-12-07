/**
 * Typed client of the agent API (app/, FastAPI + LLM agent with tools over the model API).
 *
 * The browser calls it same-origin through the nginx proxy: AGENT_BASE ("/agent" by default) maps to
 * http://agent-api:8001. Override it at build time with VITE_AGENT_BASE.
 *
 * Endpoints (app/api.py, bodies in app/schemas.py):
 *   POST   /v1/chat                          {thread_id, message, context?} -> ChatResponse
 *   POST   /v1/chat/stream                   same body -> text/event-stream (start, token, tool_start, tool_end,
 *                                            done, error; ": ping" comments while waiting)
 *   GET    /v1/threads?client_id=&limit=     -> ThreadsResponse (newest first)
 *   GET    /v1/threads/{thread_id}/messages  -> ThreadMessagesResponse (oldest first; 404 if unknown)
 *   DELETE /v1/threads/{thread_id}           -> 204 (404 if unknown)
 *   GET    /health                           -> AgentHealth
 *
 * Conversations have no login: the browser keeps a random client id in localStorage and names its threads
 * "<client_id>.<random>", so GET /v1/threads?client_id= lists them.
 *
 * Non-2xx answers, timeouts and network failures throw AgentError with a Spanish message for the UI.
 */

/** Without streaming, an LLM turn can take several seconds, more when the agent calls tools. */
export const CHAT_TIMEOUT_MS = 120_000;
/** Streaming: abort when nothing (not even a ": ping") arrives for this long; the server pings every 15 s. */
export const STREAM_IDLE_TIMEOUT_MS = 60_000;
/** Streaming: hard cap of one turn. */
export const STREAM_TOTAL_TIMEOUT_MS = 300_000;
export const HEALTH_TIMEOUT_MS = 8_000;
export const THREADS_TIMEOUT_MS = 15_000;

/** Limits of ChatRequest in app/schemas.py. */
export const MESSAGE_MAX_CHARS = 4000;
export const SUMMARY_MAX_CHARS = 1500;
export const THREAD_ID_MAX_CHARS = 128;
export const THREAD_ID_PATTERN = /^[A-Za-z0-9_.:-]{1,128}$/;
export const CLIENT_ID_PATTERN = /^[A-Za-z0-9_-]{8,40}$/;

const CLIENT_ID_KEY = 'andes3km.chat.client.v1';

const viteEnv = (import.meta as unknown as { env?: Record<string, unknown> }).env;
const envBase = typeof viteEnv?.VITE_AGENT_BASE === 'string' ? viteEnv.VITE_AGENT_BASE : undefined;

/** Base URL of the agent API, without a trailing slash. */
export const AGENT_BASE: string = (envBase ?? '/agent').replace(/\/+$/, '');

// ------------------------------------------------------------------------------------------------ types

/** What is on screen when the user asks; the agent receives it as a separate block, not as the user's text. */
export interface ChatContext {
  forecast_id: string | null;
  /** Day D of the forecast, YYYY-MM-DD. */
  day: string | null;
  /** ISO date-time of the hour selected on the map. */
  valid_time: string | null;
  place: string | null;
  lat: number | null;
  lon: number | null;
  /** Activity id of GET /v1/activities (e.g. "spraying"), when the user asks for a recommendation. */
  activity: string | null;
  /** Compact human-readable summary of the screen, at most SUMMARY_MAX_CHARS. */
  summary: string | null;
}

export interface ChatRequest {
  /** 1-128 chars of [A-Za-z0-9_.:-]; reuse it to keep the agent's memory. */
  thread_id: string;
  /** 1-4000 chars: only the user's text (it is what the history shows). */
  message: string;
  context?: ChatContext | null;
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

export interface ThreadSummary {
  thread_id: string;
  /** First user message, up to 60 chars. */
  title: string;
  created_at: string;
  updated_at: string;
  message_count: number;
  last_message_preview: string;
}

export interface ThreadsResponse {
  threads: ThreadSummary[];
}

/** One stored turn: the user's text and the agent's answer. */
export interface ThreadMessage {
  id: number;
  created_at: string;
  user_message: string;
  ai_message: string;
  tool_calls: ToolCall[];
  latency_ms: number | null;
}

export interface ThreadMessagesResponse {
  thread_id: string;
  messages: ThreadMessage[];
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

/** Callbacks of one streamed turn, called in the order the events arrive. */
export interface StreamHandlers {
  onStart?: (threadId: string) => void;
  /** Incremental answer text. */
  onToken?: (text: string) => void;
  onToolStart?: (name: string, args: Record<string, unknown>) => void;
  onToolEnd?: (name: string, status: 'success' | 'error', preview: string) => void;
}

export interface StreamOptions {
  signal?: AbortSignal | undefined;
  idleTimeoutMs?: number | undefined;
  totalTimeoutMs?: number | undefined;
}

// ------------------------------------------------------------------------------------------------ errors

/**
 * http = the agent answered 4xx/5xx (or an SSE "error" event); unavailable = the proxy could not reach agent-api
 * (502/503/504 without a JSON body) or the endpoint does not exist; timeout, aborted, network = no (complete) HTTP
 * answer; parse = the body was not the expected JSON / event stream.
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

  /** The service itself is not reachable (as opposed to one failed answer, e.g. a stream cut half-way). */
  get isUnavailable(): boolean {
    return this.kind === 'unavailable' || (this.kind === 'network' && this.status === 0);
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
    if (status === 404 && detail === 'Not Found') {
      // FastAPI's default 404: the route does not exist on this agent-api version.
      return new AgentError({ kind: 'unavailable', status, message: 'Esta versión del asistente no ofrece esta función.', url, raw: body });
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

async function readBody(response: Response): Promise<unknown> {
  const text = await response.text();
  if (!(response.headers.get('content-type') ?? '').includes('json') || !text) return text;
  try {
    return JSON.parse(text);
  } catch {
    return text;
  }
}

/** Joins the caller's signal and a timeout into one controller; `dispose` must be called when done. */
function linkedController(signal: AbortSignal | undefined, timeoutMs: number) {
  const controller = new AbortController();
  const state = { timedOut: false };
  const timer = setTimeout(() => {
    state.timedOut = true;
    controller.abort();
  }, timeoutMs);
  const onAbort = () => controller.abort();
  if (signal) {
    if (signal.aborted) controller.abort();
    else signal.addEventListener('abort', onAbort, { once: true });
  }
  return {
    controller,
    state,
    dispose: () => {
      clearTimeout(timer);
      signal?.removeEventListener('abort', onAbort);
    },
  };
}

function fetchFailure(e: unknown, timedOut: boolean, aborted: boolean, url: string): AgentError {
  if (timedOut) return new AgentError({ kind: 'timeout', status: 0, message: 'El asistente tardó demasiado en responder.', url, raw: e });
  if (aborted) return new AgentError({ kind: 'aborted', status: 0, message: 'Solicitud cancelada.', url, raw: e });
  return new AgentError({ kind: 'network', status: 0, message: 'Sin conexión con el asistente.', url, raw: e });
}

async function request<T>(
  method: 'GET' | 'POST' | 'DELETE',
  path: string,
  body: unknown,
  opts: AgentRequestOptions,
  defaultTimeout: number,
): Promise<T> {
  const url = `${AGENT_BASE}${path}`;
  const link = linkedController(opts.signal, opts.timeoutMs ?? defaultTimeout);
  try {
    let response: Response;
    try {
      response = await fetch(url, {
        method,
        headers: body === undefined ? { Accept: 'application/json' } : { Accept: 'application/json', 'Content-Type': 'application/json' },
        body: body === undefined ? null : JSON.stringify(body),
        signal: link.controller.signal,
      });
    } catch (e) {
      throw fetchFailure(e, link.state.timedOut, link.controller.signal.aborted, url);
    }

    if (response.status === 204) return undefined as T;
    const parsed = await readBody(response);
    if (!response.ok) throw errorFromResponse(response.status, parsed, url);
    if (!isRecord(parsed)) {
      // e.g. the SPA fallback answering index.html when /agent/ is not proxied.
      throw new AgentError({ kind: 'unavailable', status: response.status, message: 'El asistente no está configurado en este servidor.', url, raw: parsed });
    }
    return parsed as T;
  } catch (e) {
    if (e instanceof AgentError) throw e;
    if (link.state.timedOut) throw fetchFailure(e, true, true, url);
    if (link.controller.signal.aborted) throw fetchFailure(e, false, true, url);
    throw new AgentError({ kind: 'parse', status: 0, message: 'Respuesta inesperada del asistente.', url, raw: e });
  } finally {
    link.dispose();
  }
}

// ------------------------------------------------------------------------------------------------ SSE parsing

export interface SseEvent {
  /** "message" when the event had no "event:" line. */
  event: string;
  data: string;
}

/**
 * Incremental parser of a text/event-stream body (WHATWG rules: "event:" / "data:" fields, ":" comments, events end
 * at a blank line, \n, \r\n or \r line endings). Feed it decoded chunks split anywhere; it returns the complete events.
 */
export class SseParser {
  private buffer = '';
  private event = '';
  private data: string[] = [];

  /** Parses `chunk` (any split) and returns the events it completed. */
  push(chunk: string): SseEvent[] {
    this.buffer += chunk;
    const out: SseEvent[] = [];
    let start = 0;
    for (let i = 0; i < this.buffer.length; i++) {
      const c = this.buffer[i];
      if (c !== '\n' && c !== '\r') continue;
      // A trailing "\r" may be the first half of "\r\n": wait for the next chunk.
      if (c === '\r' && i === this.buffer.length - 1) break;
      this.line(this.buffer.slice(start, i), out);
      if (c === '\r' && this.buffer[i + 1] === '\n') i++;
      start = i + 1;
    }
    this.buffer = this.buffer.slice(start);
    return out;
  }

  /** Flushes a last event the stream ended without a blank line after. */
  end(): SseEvent[] {
    const out: SseEvent[] = [];
    if (this.buffer) this.line(this.buffer, out);
    this.buffer = '';
    this.line('', out);
    return out;
  }

  private line(line: string, out: SseEvent[]): void {
    if (line === '') {
      if (this.data.length) out.push({ event: this.event || 'message', data: this.data.join('\n') });
      this.event = '';
      this.data = [];
      return;
    }
    if (line.startsWith(':')) return; // comment (": ping")
    const colon = line.indexOf(':');
    const field = colon === -1 ? line : line.slice(0, colon);
    let value = colon === -1 ? '' : line.slice(colon + 1);
    if (value.startsWith(' ')) value = value.slice(1);
    if (field === 'event') this.event = value;
    else if (field === 'data') this.data.push(value);
  }
}

// ------------------------------------------------------------------------------------------------ calls

const CUT_MESSAGE = 'Se cortó la respuesta del asistente. Inténtalo de nuevo.';

function normalizeResponse(r: ChatResponse): ChatResponse {
  return {
    ...r,
    answer: typeof r.answer === 'string' ? r.answer : '',
    tool_calls: Array.isArray(r.tool_calls) ? r.tool_calls : [],
  };
}

function chatBody(threadId: string, message: string, context: ChatContext | null | undefined): ChatRequest {
  const body: ChatRequest = { thread_id: threadId, message: message.slice(0, MESSAGE_MAX_CHARS) };
  if (context) body.context = { ...context, summary: context.summary ? context.summary.slice(0, SUMMARY_MAX_CHARS) : null };
  return body;
}

/** POST /v1/chat: one turn of the conversation `threadId`, answered all at once. */
export function chat(threadId: string, message: string, context?: ChatContext | null, opts: AgentRequestOptions = {})
  : Promise<ChatResponse> {
  return request<ChatResponse>('POST', '/v1/chat', chatBody(threadId, message, context), opts, CHAT_TIMEOUT_MS)
    .then(normalizeResponse);
}

/**
 * POST /v1/chat/stream: one turn, streamed. Calls `handlers` as events arrive and resolves with the final
 * ChatResponse of the "done" event (sent after the turn is stored). Rejects with AgentError on an "error" event, an
 * HTTP error, a stream that ends without "done", inactivity, or abort (kind "aborted").
 */
export async function streamChat(
  threadId: string,
  message: string,
  context: ChatContext | null | undefined,
  handlers: StreamHandlers,
  opts: StreamOptions = {},
): Promise<ChatResponse> {
  const url = `${AGENT_BASE}/v1/chat/stream`;
  const idleMs = opts.idleTimeoutMs ?? STREAM_IDLE_TIMEOUT_MS;
  const link = linkedController(opts.signal, opts.totalTimeoutMs ?? STREAM_TOTAL_TIMEOUT_MS);
  let idleTimer: ReturnType<typeof setTimeout> | undefined;
  const touch = () => {
    clearTimeout(idleTimer);
    idleTimer = setTimeout(() => {
      link.state.timedOut = true;
      link.controller.abort();
    }, idleMs);
  };

  try {
    touch();
    let response: Response;
    try {
      response = await fetch(url, {
        method: 'POST',
        headers: { Accept: 'text/event-stream', 'Content-Type': 'application/json' },
        body: JSON.stringify(chatBody(threadId, message, context)),
        signal: link.controller.signal,
        cache: 'no-store',
      });
    } catch (e) {
      throw fetchFailure(e, link.state.timedOut, link.controller.signal.aborted, url);
    }
    if (!response.ok) throw errorFromResponse(response.status, await readBody(response), url);
    if (!(response.headers.get('content-type') ?? '').includes('text/event-stream') || !response.body) {
      throw new AgentError({ kind: 'unavailable', status: response.status, message: 'El asistente no está configurado en este servidor.', url });
    }

    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    const parser = new SseParser();
    // A holder object: TypeScript does not see assignments made inside the `handle` closure.
    const result: { final: ChatResponse | null } = { final: null };

    const handle = (ev: SseEvent): void => {
      let data: unknown;
      try {
        data = JSON.parse(ev.data);
      } catch {
        throw new AgentError({ kind: 'parse', status: response.status, message: 'Respuesta inesperada del asistente.', url, raw: ev });
      }
      const d = isRecord(data) ? data : {};
      switch (ev.event) {
        case 'start':
          handlers.onStart?.(typeof d.thread_id === 'string' ? d.thread_id : threadId);
          break;
        case 'token':
          if (typeof d.text === 'string' && d.text) handlers.onToken?.(d.text);
          break;
        case 'tool_start':
          handlers.onToolStart?.(String(d.name ?? ''), isRecord(d.args) ? d.args : {});
          break;
        case 'tool_end':
          handlers.onToolEnd?.(String(d.name ?? ''), d.status === 'error' ? 'error' : 'success', typeof d.preview === 'string' ? d.preview : '');
          break;
        case 'done':
          result.final = normalizeResponse(d as unknown as ChatResponse);
          break;
        case 'error':
          throw new AgentError({
            kind: 'http',
            status: response.status,
            message: typeof d.message === 'string' && d.message ? d.message : 'El asistente no pudo responder. Inténtalo de nuevo.',
            url,
            raw: d,
          });
        default:
          break; // unknown events are ignored (forward compatible)
      }
    };

    try {
      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        touch();
        for (const ev of parser.push(decoder.decode(value, { stream: true }))) handle(ev);
        if (result.final) break;
      }
      if (!result.final) for (const ev of parser.push(decoder.decode()).concat(parser.end())) handle(ev);
    } catch (e) {
      if (e instanceof AgentError) throw e;
      if (link.state.timedOut || link.controller.signal.aborted) throw fetchFailure(e, link.state.timedOut, true, url);
      throw new AgentError({ kind: 'network', status: response.status, message: CUT_MESSAGE, url, raw: e });
    } finally {
      reader.cancel().catch(() => undefined);
    }
    if (!result.final) {
      throw new AgentError({ kind: 'network', status: response.status, message: CUT_MESSAGE, url });
    }
    return result.final;
  } finally {
    clearTimeout(idleTimer);
    link.dispose();
  }
}

/** GET /v1/threads: this browser's conversations, newest first. */
export function listThreads(clientId: string, limit = 50, opts: AgentRequestOptions = {}): Promise<ThreadSummary[]> {
  const q = new URLSearchParams({ client_id: clientId, limit: String(limit) });
  return request<ThreadsResponse>('GET', `/v1/threads?${q}`, undefined, opts, THREADS_TIMEOUT_MS)
    .then((r) => (Array.isArray(r.threads) ? r.threads : []));
}

/** GET /v1/threads/{id}/messages: the stored turns, oldest first. Throws AgentError status 404 if unknown. */
export function threadMessages(threadId: string, opts: AgentRequestOptions = {}): Promise<ThreadMessage[]> {
  return request<ThreadMessagesResponse>('GET', `/v1/threads/${encodeURIComponent(threadId)}/messages`, undefined, opts, THREADS_TIMEOUT_MS)
    .then((r) => (Array.isArray(r.messages) ? r.messages : []));
}

/** DELETE /v1/threads/{id}: removes the log and the agent's memory of the thread. */
export function deleteThread(threadId: string, opts: AgentRequestOptions = {}): Promise<void> {
  return request<void>('DELETE', `/v1/threads/${encodeURIComponent(threadId)}`, undefined, opts, THREADS_TIMEOUT_MS);
}

/** GET /health of the agent API. */
export function health(opts: AgentRequestOptions = {}): Promise<AgentHealth> {
  return request<AgentHealth>('GET', '/health', undefined, opts, HEALTH_TIMEOUT_MS);
}

// ------------------------------------------------------------------------------------------------ ids

function randomHex(bytes: number): string {
  const buf = new Uint8Array(bytes);
  globalThis.crypto.getRandomValues(buf);
  return Array.from(buf, (b) => b.toString(16).padStart(2, '0')).join('');
}

let memoryClientId: string | null = null;

/** This browser's random id (CLIENT_ID_PATTERN), created once and kept in localStorage. */
export function getClientId(): string {
  try {
    const saved = globalThis.localStorage?.getItem(CLIENT_ID_KEY);
    if (saved && CLIENT_ID_PATTERN.test(saved)) return saved;
  } catch {
    // Storage disabled: fall through to an in-memory id.
  }
  memoryClientId ??= `c${randomHex(12)}`;
  try {
    globalThis.localStorage?.setItem(CLIENT_ID_KEY, memoryClientId);
  } catch {
    // Ignore: the id then lives for this page load only.
  }
  return memoryClientId;
}

/** A new thread id "<client_id>.<16 hex>" that matches THREAD_ID_PATTERN. */
export function newThreadId(clientId: string = getClientId()): string {
  return `${clientId}.${randomHex(8)}`;
}

/** Whether `threadId` belongs to `clientId` (prefix "<client_id>."). */
export function isOwnThread(threadId: string, clientId: string = getClientId()): boolean {
  return THREAD_ID_PATTERN.test(threadId) && threadId.startsWith(`${clientId}.`);
}

export const agentApi = {
  chat,
  streamChat,
  listThreads,
  threadMessages,
  deleteThread,
  health,
  getClientId,
  newThreadId,
  isOwnThread,
};
