/**
 * Asistente: chat with the agent API (app/, POST /v1/chat through the nginx /agent/ proxy).
 *
 * - One thread id per browser (localStorage), "Nueva conversación" starts another; messages are kept per thread.
 * - When a forecast is on screen, a compact context block (context.ts) is prepended to the message that is sent, so
 *   the agent answers with the numbers in view. The UI shows only the user's text plus a small tag.
 * - If agent-api is down or not configured, an inline status explains it and the rest of the app keeps working.
 */

import { useCallback, useEffect, useRef, useState, type FormEvent, type KeyboardEvent } from 'react';
import { AgentError, agentApi, type AgentHealth, type ToolCall } from '../../api/agent.ts';
import { useAssets } from '../../state/assets.tsx';
import { limaDateLabel, limaTimeLabel } from '../../state/selectors.ts';
import { useAppState } from '../../state/store.ts';
import { buildForecastContext, resolveContextPoint, withContext } from './context.ts';
import Markdown from './Markdown.tsx';
import s from './ChatPanel.module.css';

const THREAD_KEY = 'andes3km.chat.thread.v1';
const MESSAGES_KEY = (thread: string) => `andes3km.chat.messages.v1.${thread}`;
const MAX_STORED = 60;
const INPUT_MAX = 2500;
const TOOL_RESULT_MAX = 1500;

const SUGGESTIONS = [
  '¿Habrá helada esta noche en Huaraz?',
  '¿A qué hora conviene fumigar?',
  'Explícame qué ves en el mapa',
];

type Role = 'user' | 'assistant' | 'error';

interface StoredToolCall {
  name: string;
  status: string;
  args: string;
  result: string;
}

interface ChatMessage {
  id: string;
  role: Role;
  text: string;
  /** ISO time the message was added. */
  at: string;
  /** User message sent with the forecast context block. */
  withContext?: boolean;
  /** Assistant: tools the agent called in this turn. */
  toolCalls?: StoredToolCall[];
  /** Assistant: server latency, ms. */
  latencyMs?: number;
}

type HealthState =
  | { status: 'checking' }
  | { status: 'ok'; detail: AgentHealth }
  | { status: 'degraded'; detail: AgentHealth; reason: string }
  | { status: 'down'; reason: string };

// ------------------------------------------------------------------------------------------------ storage

function readThread(): string {
  try {
    const saved = globalThis.localStorage?.getItem(THREAD_KEY);
    if (saved && /^[A-Za-z0-9_.:-]{1,128}$/.test(saved)) return saved;
  } catch {
    // Storage disabled: use an in-memory thread.
  }
  const fresh = agentApi.newThreadId();
  writeThread(fresh);
  return fresh;
}

function writeThread(thread: string): void {
  try {
    globalThis.localStorage?.setItem(THREAD_KEY, thread);
  } catch {
    // Ignore: convenience only.
  }
}

function isMessage(value: unknown): value is ChatMessage {
  if (typeof value !== 'object' || value === null) return false;
  const m = value as ChatMessage;
  return typeof m.id === 'string' && typeof m.text === 'string' && (m.role === 'user' || m.role === 'assistant' || m.role === 'error');
}

function readMessages(thread: string): ChatMessage[] {
  try {
    const raw = globalThis.localStorage?.getItem(MESSAGES_KEY(thread));
    const parsed: unknown = raw ? JSON.parse(raw) : [];
    return Array.isArray(parsed) ? parsed.filter(isMessage).slice(-MAX_STORED) : [];
  } catch {
    return [];
  }
}

function writeMessages(thread: string, messages: ChatMessage[]): void {
  try {
    globalThis.localStorage?.setItem(MESSAGES_KEY(thread), JSON.stringify(messages.slice(-MAX_STORED)));
  } catch {
    // Storage full: the conversation still lives in the agent's memory.
  }
}

function clearMessages(thread: string): void {
  try {
    globalThis.localStorage?.removeItem(MESSAGES_KEY(thread));
  } catch {
    // Ignore.
  }
}

// ------------------------------------------------------------------------------------------------ helpers

let seq = 0;
const messageId = () => `${Date.now().toString(36)}-${(seq++).toString(36)}`;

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

function toStoredTools(calls: ToolCall[]): StoredToolCall[] {
  return calls.map((c) => ({
    name: c.name,
    // The agent's tools report failures as {"error": ...} with status "success".
    status: typeof c.result === 'object' && c.result !== null && 'error' in c.result ? 'error' : c.status,
    args: compactJson(c.args, 400),
    result: compactJson(c.result, TOOL_RESULT_MAX),
  }));
}

function seconds(ms: number): string {
  return `${(ms / 1000).toFixed(1)} s`;
}

/** "Huaraz" from "Huaraz, ciudad"; "punto del mapa" for an unnamed clicked pixel. */
function shortPlace(name: string | undefined): string | null {
  if (!name) return null;
  return name.startsWith('punto elegido') ? 'punto del mapa' : name.split(',')[0];
}

function healthOf(detail: AgentHealth): HealthState {
  if (detail.database !== 'ok') return { status: 'degraded', detail, reason: 'La base de datos de conversaciones no responde.' };
  if (detail.model_api !== 'ok') return { status: 'degraded', detail, reason: 'El asistente no ve la API del modelo; responderá sin sus herramientas.' };
  return { status: 'ok', detail };
}

function healthTitle(h: HealthState): string {
  switch (h.status) {
    case 'checking':
      return 'Comprobando el asistente…';
    case 'ok':
      return 'Asistente en línea';
    case 'degraded':
      return `Asistente en línea con avisos: ${h.reason}`;
    default:
      return `Asistente no disponible: ${h.reason}`;
  }
}

// ------------------------------------------------------------------------------------------------ component

export default function ChatPanel() {
  const state = useAppState();
  const { grid, places } = useAssets();

  const [thread, setThread] = useState<string>(readThread);
  const [messages, setMessages] = useState<ChatMessage[]>(() => readMessages(thread));
  const [input, setInput] = useState('');
  const [pendingSince, setPendingSince] = useState<number | null>(null);
  const [elapsed, setElapsed] = useState(0);
  const [health, setHealth] = useState<HealthState>({ status: 'checking' });

  const abortRef = useRef<AbortController | null>(null);
  const listRef = useRef<HTMLDivElement | null>(null);
  const inputRef = useRef<HTMLTextAreaElement | null>(null);
  // Latest store/assets for the send callback without re-creating it on every store change.
  const contextRef = useRef({ state, grid, places });
  contextRef.current = { state, grid, places };

  const pending = pendingSince !== null;

  // Persist the conversation of the current thread.
  useEffect(() => {
    writeMessages(thread, messages);
  }, [thread, messages]);

  // Keep the newest message in view.
  useEffect(() => {
    const el = listRef.current;
    if (el) el.scrollTop = el.scrollHeight;
  }, [messages, pending]);

  // Elapsed seconds while waiting for an answer.
  useEffect(() => {
    if (pendingSince === null) return undefined;
    setElapsed(0);
    const timer = setInterval(() => setElapsed(Date.now() - pendingSince), 250);
    return () => clearInterval(timer);
  }, [pendingSince]);

  const checkHealth = useCallback(async (signal?: AbortSignal) => {
    try {
      const detail = await agentApi.health({ signal });
      setHealth(healthOf(detail));
    } catch (e) {
      if (e instanceof AgentError && e.kind === 'aborted') return;
      setHealth({ status: 'down', reason: e instanceof Error ? e.message : String(e) });
    }
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    void checkHealth(controller.signal);
    return () => controller.abort();
  }, [checkHealth]);

  // While down, retry every 30 s so the panel recovers on its own when agent-api comes up.
  useEffect(() => {
    if (health.status !== 'down') return undefined;
    const timer = setInterval(() => void checkHealth(), 30_000);
    return () => clearInterval(timer);
  }, [health.status, checkHealth]);

  // Cancel an in-flight request on unmount.
  useEffect(() => () => abortRef.current?.abort(), []);

  const ask = useCallback(
    async (text: string, opts: { addUser: boolean }) => {
      const question = text.trim().slice(0, INPUT_MAX);
      if (!question || abortRef.current) return;
      const { state: st, grid: g, places: p } = contextRef.current;
      const context = buildForecastContext({ state: st, grid: g, places: p });
      if (opts.addUser) {
        setMessages((list) => [
          ...list,
          { id: messageId(), role: 'user', text: question, at: new Date().toISOString(), withContext: !!context },
        ]);
      }
      const controller = new AbortController();
      abortRef.current = controller;
      setPendingSince(Date.now());
      try {
        const reply = await agentApi.chat(thread, withContext(question, context), { signal: controller.signal });
        setMessages((list) => [
          ...list,
          {
            id: messageId(),
            role: 'assistant',
            text: reply.answer.trim() || '(El asistente no devolvió texto.)',
            at: reply.created_at || new Date().toISOString(),
            toolCalls: reply.tool_calls.length ? toStoredTools(reply.tool_calls) : undefined,
            latencyMs: reply.latency_ms,
          },
        ]);
        if (health.status !== 'ok') void checkHealth();
      } catch (e) {
        if (e instanceof AgentError && e.kind === 'aborted') return;
        const message = e instanceof Error ? e.message : String(e);
        setMessages((list) => [...list, { id: messageId(), role: 'error', text: message, at: new Date().toISOString() }]);
        if (e instanceof AgentError && e.isUnavailable) setHealth({ status: 'down', reason: message });
      } finally {
        if (abortRef.current === controller) abortRef.current = null;
        setPendingSince(null);
      }
    },
    [thread, health.status, checkHealth],
  );

  const submit = (e?: FormEvent) => {
    e?.preventDefault();
    if (pending || !input.trim()) return;
    const text = input;
    setInput('');
    void ask(text, { addUser: true });
    inputRef.current?.focus();
  };

  const onKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) {
      e.preventDefault();
      submit();
    }
  };

  const retry = (errorId: string) => {
    const index = messages.findIndex((m) => m.id === errorId);
    const lastUser = [...messages.slice(0, index)].reverse().find((m) => m.role === 'user');
    if (!lastUser) return;
    setMessages((list) => list.filter((m) => m.id !== errorId));
    void ask(lastUser.text, { addUser: false });
  };

  const newConversation = () => {
    abortRef.current?.abort();
    abortRef.current = null;
    setPendingSince(null);
    clearMessages(thread);
    const fresh = agentApi.newThreadId();
    writeThread(fresh);
    setThread(fresh);
    setMessages([]);
    setInput('');
    inputRef.current?.focus();
  };

  // Auto-grow the textarea up to about five lines.
  useEffect(() => {
    const el = inputRef.current;
    if (!el) return;
    el.style.height = 'auto';
    el.style.height = `${Math.min(el.scrollHeight, 112)}px`;
  }, [input]);

  const forecast = state.forecast;
  const selectedTime = forecast?.forecasts[state.selectedHourIndex]?.valid_time;
  const contextLabel = forecast
    ? [
      selectedTime ? `${limaDateLabel(selectedTime)} ${limaTimeLabel(selectedTime)}` : null,
      shortPlace(resolveContextPoint({ state, grid, places })?.name),
    ].filter(Boolean).join(' · ')
    : null;

  const down = health.status === 'down';

  return (
    <section className={s.panel} aria-label="Asistente">
      <header className={s.header}>
        <div className={s.titleRow}>
          <span className={`${s.dot} ${s[`dot_${health.status}`]}`} title={healthTitle(health)} aria-hidden="true" />
          <h2 className={s.title}>Asistente</h2>
          <span className="visually-hidden">{healthTitle(health)}</span>
        </div>
        <button type="button" className={s.ghostButton} onClick={newConversation} title="Empieza un hilo nuevo; el asistente olvida lo anterior">
          <svg viewBox="0 0 16 16" width="13" height="13" aria-hidden="true">
            <path d="M8 3v10M3 8h10" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" />
          </svg>
          Nueva conversación
        </button>
      </header>

      {down || health.status === 'degraded' ? (
        <div className={down ? s.statusDown : s.statusWarn} role="status" data-testid="chat-status">
          <div>
            <strong>{down ? 'Asistente no disponible' : 'Asistente con avisos'}</strong>
            <span>{health.reason}</span>
          </div>
          <button type="button" className={s.linkButton} onClick={() => { setHealth({ status: 'checking' }); void checkHealth(); }}>
            Reintentar
          </button>
        </div>
      ) : null}

      <div className={s.list} ref={listRef} aria-live="polite" aria-busy={pending}>
        {messages.length === 0 ? (
          <div className={s.empty}>
            <p className={s.emptyText}>Pregunta sobre el pronóstico en pantalla: heladas, horas, lugares.</p>
            <div className={s.chips}>
              {SUGGESTIONS.map((q) => (
                <button key={q} type="button" className={s.chip} disabled={pending} onClick={() => void ask(q, { addUser: true })}>
                  {q}
                </button>
              ))}
            </div>
          </div>
        ) : null}

        {messages.map((m) => (
          <MessageBubble key={m.id} message={m} onRetry={m.role === 'error' ? () => retry(m.id) : undefined} disabled={pending} />
        ))}

        {pending ? (
          <div className={`${s.row} ${s.rowAssistant}`}>
            <div className={`${s.bubble} ${s.bubbleAssistant} ${s.typing}`} aria-label="El asistente está escribiendo">
              <span className={s.typingDots} aria-hidden="true"><i /><i /><i /></span>
              <span className={s.meta}>{seconds(elapsed)}</span>
            </div>
          </div>
        ) : null}
      </div>

      <form className={s.composer} onSubmit={submit}>
        <div className={s.contextLine} title={contextLabel ? 'Cada pregunta se envía con un resumen del pronóstico en pantalla' : undefined}>
          {contextLabel ? (
            <>
              <span className={s.contextDot} aria-hidden="true" />
              Contexto: {contextLabel}
            </>
          ) : (
            'Sin pronóstico: predice uno para respuestas con datos'
          )}
        </div>
        <div className={s.inputRow}>
          <label htmlFor="chat-input" className="visually-hidden">Mensaje para el asistente</label>
          <textarea
            id="chat-input"
            ref={inputRef}
            className={s.input}
            rows={1}
            maxLength={INPUT_MAX}
            placeholder="Escribe tu pregunta…"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={onKeyDown}
          />
          <button type="submit" className={s.send} disabled={pending || !input.trim()} aria-label="Enviar">
            <svg viewBox="0 0 16 16" width="15" height="15" aria-hidden="true">
              <path d="M2.5 8h10M8.5 3.5 13 8l-4.5 4.5" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
          </button>
        </div>
      </form>
    </section>
  );
}

// ------------------------------------------------------------------------------------------------ bubble

function MessageBubble({ message, onRetry, disabled }: { message: ChatMessage; onRetry?: (() => void) | undefined; disabled: boolean }) {
  if (message.role === 'user') {
    return (
      <div className={`${s.row} ${s.rowUser}`} data-message-role="user">
        <div className={`${s.bubble} ${s.bubbleUser}`}>
          <p className={s.userText}>{message.text}</p>
          {message.withContext ? (
            <span className={s.tag} title="Se envió junto con un resumen del pronóstico en pantalla">con contexto del pronóstico</span>
          ) : null}
        </div>
      </div>
    );
  }
  if (message.role === 'error') {
    return (
      <div className={`${s.row} ${s.rowAssistant}`}>
        <div className={`${s.bubble} ${s.bubbleError}`} role="alert" data-message-role="error">
          <span>{message.text}</span>
          {onRetry ? (
            <button type="button" className={s.linkButton} onClick={onRetry} disabled={disabled}>Reintentar</button>
          ) : null}
        </div>
      </div>
    );
  }
  const tools = message.toolCalls ?? [];
  return (
    <div className={`${s.row} ${s.rowAssistant}`} data-message-role="assistant">
      <div className={`${s.bubble} ${s.bubbleAssistant}`}>
        <Markdown text={message.text} />
        {tools.length || message.latencyMs != null ? (
          <div className={s.footer}>
            {tools.length ? (
              <details className={s.tools}>
                <summary>Herramientas usadas ({tools.length})</summary>
                <ul>
                  {tools.map((t, i) => (
                    <li key={`${t.name}-${i}`}>
                      <div className={s.toolHead}>
                        <code className={s.code}>{t.name}</code>
                        <span className={t.status === 'success' ? s.toolOk : s.toolErr}>{t.status === 'success' ? 'ok' : t.status}</span>
                      </div>
                      {t.args && t.args !== '{}' ? <pre className={s.pre}>{t.args}</pre> : null}
                      {t.result ? <pre className={s.pre}>{t.result}</pre> : null}
                    </li>
                  ))}
                </ul>
              </details>
            ) : <span />}
            {message.latencyMs != null ? <span className={s.meta}>{seconds(message.latencyMs)}</span> : null}
          </div>
        ) : null}
      </div>
    </div>
  );
}
