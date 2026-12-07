/**
 * Chat panel model: message types, the local cache of each thread, the conversion of stored turns
 * (GET /v1/threads/{id}/messages) into messages, Spanish labels of the agent's tools, and small formatters.
 */

import type { ThreadMessage, ToolCall } from '../../api/agent.ts';

export type Role = 'user' | 'assistant' | 'error';

export interface StoredToolCall {
  name: string;
  status: string;
  args: string;
  result: string;
}

export interface ChatMessage {
  id: string;
  role: Role;
  text: string;
  /** ISO time the message was added. */
  at: string;
  /** User message sent with the screen context. */
  withContext?: boolean | undefined;
  /** Assistant: tools the agent called in this turn. */
  toolCalls?: StoredToolCall[] | undefined;
  /** Assistant: server latency, ms. */
  latencyMs?: number | undefined;
  /** Assistant: the user stopped it (or the stream broke) before the end; `text` is partial. */
  partial?: boolean | undefined;
}

/** Live tool activity while a turn streams. */
export interface LiveTool {
  name: string;
  status: 'running' | 'success' | 'error';
  preview: string;
}

/** The assistant turn being streamed. */
export interface StreamingTurn {
  text: string;
  tools: LiveTool[];
  startedAt: number;
}

// ------------------------------------------------------------------------------------------------ ids, storage

let seq = 0;
export const messageId = () => `${Date.now().toString(36)}-${(seq++).toString(36)}`;

const THREAD_KEY = 'andes3km.chat.thread.v2';
const MESSAGES_KEY = (thread: string) => `andes3km.chat.messages.v2.${thread}`;
const MAX_STORED = 60;
const TOOL_RESULT_MAX = 1500;

export function readCurrentThread(): string | null {
  try {
    return globalThis.localStorage?.getItem(THREAD_KEY) ?? null;
  } catch {
    return null;
  }
}

export function writeCurrentThread(thread: string): void {
  try {
    globalThis.localStorage?.setItem(THREAD_KEY, thread);
  } catch {
    // Convenience only.
  }
}

function isMessage(value: unknown): value is ChatMessage {
  if (typeof value !== 'object' || value === null) return false;
  const m = value as ChatMessage;
  return typeof m.id === 'string' && typeof m.text === 'string' && (m.role === 'user' || m.role === 'assistant' || m.role === 'error');
}

/** Local copy of a thread (instant display, and fallback when the history service is down). */
export function readCachedMessages(thread: string): ChatMessage[] {
  try {
    const raw = globalThis.localStorage?.getItem(MESSAGES_KEY(thread));
    const parsed: unknown = raw ? JSON.parse(raw) : [];
    return Array.isArray(parsed) ? parsed.filter(isMessage).slice(-MAX_STORED) : [];
  } catch {
    return [];
  }
}

export function writeCachedMessages(thread: string, messages: ChatMessage[]): void {
  try {
    if (messages.length) globalThis.localStorage?.setItem(MESSAGES_KEY(thread), JSON.stringify(messages.slice(-MAX_STORED)));
    else globalThis.localStorage?.removeItem(MESSAGES_KEY(thread));
  } catch {
    // Storage full: the server keeps the conversation.
  }
}

export function clearCachedMessages(thread: string): void {
  try {
    globalThis.localStorage?.removeItem(MESSAGES_KEY(thread));
  } catch {
    // Ignore.
  }
}

// ------------------------------------------------------------------------------------------------ conversions

function compactJson(value: unknown, max: number): string {
  let text: string;
  try {
    text = typeof value === 'string' ? value : JSON.stringify(value, null, 1);
  } catch {
    text = String(value);
  }
  text = text ?? '';
  return text.length > max ? `${text.slice(0, max)}…` : text;
}

/** A tool that answered {"error": ...} counts as failed even if the call itself succeeded. */
function toolFailed(call: ToolCall): boolean {
  return typeof call.result === 'object' && call.result !== null && 'error' in call.result;
}

export function toStoredTools(calls: ToolCall[]): StoredToolCall[] {
  return calls.map((c) => ({
    name: c.name,
    status: toolFailed(c) ? 'error' : c.status,
    args: compactJson(c.args, 400),
    result: compactJson(c.result, TOOL_RESULT_MAX),
  }));
}

/**
 * Stored turns -> user/assistant messages. `cached` is the local copy of the same thread: its "con contexto" tags
 * are carried over to the user messages with the same text (the server does not store the context).
 */
export function fromThreadMessages(turns: ThreadMessage[], cached: ChatMessage[]): ChatMessage[] {
  const tagged = cached.filter((m) => m.role === 'user' && m.withContext).map((m) => m.text);
  const out: ChatMessage[] = [];
  for (const t of turns) {
    const at = t.created_at || new Date().toISOString();
    const tagIndex = tagged.indexOf(t.user_message);
    if (tagIndex >= 0) tagged.splice(tagIndex, 1);
    out.push({ id: `u${t.id}`, role: 'user', text: t.user_message, at, withContext: tagIndex >= 0 });
    const calls = Array.isArray(t.tool_calls) ? t.tool_calls : [];
    out.push({
      id: `a${t.id}`,
      role: 'assistant',
      text: t.ai_message?.trim() || '(El asistente no devolvió texto.)',
      at,
      toolCalls: calls.length ? toStoredTools(calls) : undefined,
      latencyMs: typeof t.latency_ms === 'number' ? t.latency_ms : undefined,
    });
  }
  return out;
}

// ------------------------------------------------------------------------------------------------ labels

const TOOL_LABELS: Record<string, { running: string; done: string }> = {
  find_place: { running: 'Buscando el lugar…', done: 'Lugar ubicado' },
  get_forecast_overview: { running: 'Revisando el pronóstico general…', done: 'Pronóstico general' },
  get_point_forecast: { running: 'Consultando el pronóstico del punto…', done: 'Pronóstico del punto' },
  get_frost_risk: { running: 'Consultando riesgo de helada…', done: 'Riesgo de helada' },
  get_area_alerts: { running: 'Revisando alertas del área…', done: 'Alertas del área' },
  get_activity_recommendation: { running: 'Calculando la recomendación…', done: 'Recomendación calculada' },
  list_activities: { running: 'Consultando actividades…', done: 'Actividades' },
  get_model_info: { running: 'Consultando el modelo…', done: 'Ficha del modelo' },
};

/** Spanish label of a tool, for the live chips and the "Herramientas usadas" list. */
export function toolLabel(name: string, status: LiveTool['status'] | string): string {
  const labels = TOOL_LABELS[name];
  if (!labels) return status === 'running' ? `Usando ${name}…` : name;
  if (status === 'running') return labels.running;
  return status === 'error' ? `${labels.done}: sin datos` : labels.done;
}

/**
 * Infinitive phrase for "¿Cuándo conviene …?" per activity id of GET /v1/activities; unknown ids fall back to the
 * activity's Spanish name.
 */
const ACTIVITY_PHRASES: Record<string, string> = {
  frost_protection: 'proteger cultivos y ganado de la helada',
  spraying: 'fumigar',
  crop_drying: 'secar la cosecha al aire libre',
  drone_flight: 'volar dron',
  mountaineering: 'hacer trekking o ascenso de montaña',
  outdoor_works: 'hacer obras o vaciar concreto',
};

export function activityPhrase(id: string, name: string): string {
  return ACTIVITY_PHRASES[id] ?? `la actividad «${name}»`;
}

export function seconds(ms: number): string {
  return `${(ms / 1000).toFixed(1)} s`;
}

const relative = new Intl.RelativeTimeFormat('es', { numeric: 'auto' });
const shortDate = new Intl.DateTimeFormat('es-PE', { day: 'numeric', month: 'short', timeZone: 'America/Lima' });

/** "hace un momento", "hace 5 min", "hace 2 h", "ayer", "hace 3 días", or "12 jul" for older dates. */
export function relativeDate(iso: string, now = Date.now()): string {
  const t = Date.parse(iso);
  if (!Number.isFinite(t)) return '';
  const diff = Math.max(0, now - t) / 1000;
  if (diff < 60) return 'hace un momento';
  if (diff < 3600) return `hace ${Math.floor(diff / 60)} min`;
  if (diff < 86_400) return `hace ${Math.floor(diff / 3600)} h`;
  const days = Math.floor(diff / 86_400);
  if (days < 7) return relative.format(-days, 'day');
  return shortDate.format(new Date(t)).replace('.', '');
}

/** "9 de julio" from "2024-07-09". */
export function longDay(day: string): string {
  return new Date(`${day}T12:00:00Z`).toLocaleDateString('es-PE', { day: 'numeric', month: 'long', timeZone: 'UTC' });
}
