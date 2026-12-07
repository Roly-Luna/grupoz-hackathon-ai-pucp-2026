/**
 * Asistente: chat with the agent API (app/) through the nginx /agent/ proxy.
 *
 * - Answers stream token by token from POST /v1/chat/stream (SSE over fetch); tool activity shows as live chips and
 *   a "Detener" button aborts the turn. If the server has no streaming endpoint, it falls back to POST /v1/chat.
 * - Conversations: thread ids are "<client_id>.<random>" (client id in localStorage). "Conversaciones" lists them
 *   (GET /v1/threads), reopens one (GET /v1/threads/{id}/messages) or deletes it (DELETE). The last thread reopens on
 *   page load.
 * - When a forecast is on screen, every message carries a structured `context` (forecast id, day, hour, point,
 *   activity, summary); the UI shows only the user's text plus a small tag.
 * - "Obtener recomendación" asks the agent for the best hours of an activity at the point and day on screen.
 * - If agent-api is down or not configured, an inline status explains it and the rest of the app keeps working.
 */

import { useCallback, useEffect, useRef, useState, type FormEvent, type KeyboardEvent } from 'react';
import { AgentError, agentApi, type AgentHealth, type ChatResponse, type StreamHandlers, type ThreadSummary } from '../../api/agent.ts';
import { useAssets } from '../../state/assets.tsx';
import { hasFullGrid, limaDateLabel, limaTimeLabel } from '../../state/selectors.ts';
import { useAppState } from '../../state/store.ts';
import {
  activityPhrase,
  clearCachedMessages,
  fromThreadMessages,
  longDay,
  messageId,
  readCachedMessages,
  readCurrentThread,
  toStoredTools,
  writeCachedMessages,
  writeCurrentThread,
  type ChatMessage,
  type StreamingTurn,
} from './chatModel.ts';
import { buildChatContext, forecastDay, resolveContextPoint, shortName } from './context.ts';
import { MessageBubble, StreamingBubble } from './Messages.tsx';
import RecommendAction from './RecommendAction.tsx';
import ThreadList, { type ThreadsStatus } from './ThreadList.tsx';
import s from './ChatPanel.module.css';

const INPUT_MAX = 2500;

const SUGGESTIONS = [
  '¿Habrá helada esta noche en Huaraz?',
  '¿Qué zonas tienen más riesgo de helada?',
  'Explícame qué ves en el mapa',
];

type HealthState =
  | { status: 'checking' }
  | { status: 'ok'; detail: AgentHealth }
  | { status: 'degraded'; detail: AgentHealth; reason: string }
  | { status: 'down'; reason: string };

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

/** "Huaraz" from "Huaraz, ciudad"; "punto del mapa" for an unnamed clicked pixel. */
function shortPlace(name: string | undefined): string | null {
  if (!name) return null;
  return name.startsWith('punto elegido') ? 'punto del mapa' : shortName(name);
}

const errorText = (e: unknown) => (e instanceof Error ? e.message : String(e));

// ------------------------------------------------------------------------------------------------ component

export default function ChatPanel() {
  const state = useAppState();
  const { grid, places } = useAssets();

  const [clientId] = useState(agentApi.getClientId);
  // The last thread of this browser, if it is still a valid one; otherwise a fresh id (and maybe the newest listed).
  const [restored] = useState(() => {
    const saved = readCurrentThread();
    return saved && agentApi.isOwnThread(saved, clientId) ? saved : null;
  });
  const [thread, setThread] = useState<string>(() => restored ?? agentApi.newThreadId(clientId));
  const [messages, setMessages] = useState<ChatMessage[]>(() => readCachedMessages(thread));
  const [input, setInput] = useState('');
  const [streaming, setStreaming] = useState<StreamingTurn | null>(null);
  const [elapsed, setElapsed] = useState(0);
  const [health, setHealth] = useState<HealthState>({ status: 'checking' });
  const [loadingThread, setLoadingThread] = useState(false);

  const [drawerOpen, setDrawerOpen] = useState(false);
  const [threads, setThreads] = useState<ThreadSummary[]>([]);
  const [threadsStatus, setThreadsStatus] = useState<ThreadsStatus>('idle');
  const [threadsError, setThreadsError] = useState<string | null>(null);

  const abortRef = useRef<AbortController | null>(null);
  const loadRef = useRef<AbortController | null>(null);
  const listRef = useRef<HTMLDivElement | null>(null);
  const inputRef = useRef<HTMLTextAreaElement | null>(null);
  const stickRef = useRef(true);
  const threadRef = useRef(thread);
  threadRef.current = thread;
  /** Bumped on every send, so a history load that finishes later does not overwrite the new messages. */
  const sendSeqRef = useRef(0);
  // Latest store/assets for the callbacks without re-creating them on every store change.
  const contextRef = useRef({ state, grid, places });
  contextRef.current = { state, grid, places };

  const pending = streaming !== null;

  // Persist the current thread and its local copy.
  useEffect(() => writeCurrentThread(thread), [thread]);
  useEffect(() => writeCachedMessages(thread, messages), [thread, messages]);

  // Follow the newest message: always for a new message, while streaming only if the user has not scrolled up.
  const onListScroll = () => {
    const el = listRef.current;
    if (el) stickRef.current = el.scrollHeight - el.scrollTop - el.clientHeight < 60;
  };
  useEffect(() => {
    const el = listRef.current;
    if (!el) return;
    el.scrollTop = el.scrollHeight;
    stickRef.current = true;
  }, [messages]);
  useEffect(() => {
    const el = listRef.current;
    if (el && stickRef.current) el.scrollTop = el.scrollHeight;
  }, [streaming]);

  // Elapsed time while a turn is in flight.
  const startedAt = streaming?.startedAt ?? null;
  useEffect(() => {
    if (startedAt === null) return undefined;
    setElapsed(Date.now() - startedAt);
    const timer = setInterval(() => setElapsed(Date.now() - startedAt), 250);
    return () => clearInterval(timer);
  }, [startedAt]);

  // ---------------------------------------------------------------------------------------------- health

  const checkHealth = useCallback(async (signal?: AbortSignal) => {
    try {
      const detail = await agentApi.health({ signal });
      setHealth(healthOf(detail));
    } catch (e) {
      if (e instanceof AgentError && e.kind === 'aborted') return;
      setHealth({ status: 'down', reason: errorText(e) });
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

  // ---------------------------------------------------------------------------------------------- threads

  const refreshThreads = useCallback(async (silent = false): Promise<ThreadSummary[] | null> => {
    if (!silent) setThreadsStatus('loading');
    try {
      const list = await agentApi.listThreads(clientId);
      setThreads(list);
      setThreadsStatus('ok');
      setThreadsError(null);
      return list;
    } catch (e) {
      if (!silent) {
        setThreadsStatus('error');
        setThreadsError(`No se pudo cargar el historial: ${errorText(e)}`);
      }
      return null;
    }
  }, [clientId]);

  /** Replaces the messages of `id` with the server's copy (keeps the local copy when the server has none). */
  const loadThread = useCallback(async (id: string) => {
    loadRef.current?.abort();
    const controller = new AbortController();
    loadRef.current = controller;
    const seqAtStart = sendSeqRef.current;
    setLoadingThread(true);
    try {
      const turns = await agentApi.threadMessages(id, { signal: controller.signal });
      if (threadRef.current !== id || sendSeqRef.current !== seqAtStart || !turns.length) return;
      setMessages(fromThreadMessages(turns, readCachedMessages(id)));
    } catch {
      // 404 = a new thread with no stored turn yet; other errors: keep the local copy.
    } finally {
      if (loadRef.current === controller) {
        loadRef.current = null;
        setLoadingThread(false);
      }
    }
  }, []);

  const stopTurn = useCallback(() => {
    abortRef.current?.abort();
  }, []);

  const openThread = useCallback((id: string) => {
    setDrawerOpen(false);
    if (id === threadRef.current) return;
    stopTurn();
    setThread(id);
    threadRef.current = id;
    setMessages(readCachedMessages(id));
    void loadThread(id);
  }, [loadThread, stopTurn]);

  const newConversation = useCallback(() => {
    stopTurn();
    loadRef.current?.abort();
    const fresh = agentApi.newThreadId(clientId);
    setThread(fresh);
    threadRef.current = fresh;
    setMessages([]);
    setInput('');
    setDrawerOpen(false);
    inputRef.current?.focus();
  }, [clientId, stopTurn]);

  const removeThread = useCallback(async (id: string) => {
    try {
      await agentApi.deleteThread(id);
    } catch (e) {
      if (!(e instanceof AgentError && e.status === 404 && e.kind === 'http')) {
        setThreadsStatus('error');
        setThreadsError(`No se pudo borrar: ${errorText(e)}`);
        return;
      }
    }
    clearCachedMessages(id);
    setThreads((list) => list.filter((t) => t.thread_id !== id));
    if (id === threadRef.current) {
      stopTurn();
      const fresh = agentApi.newThreadId(clientId);
      setThread(fresh);
      threadRef.current = fresh;
      setMessages([]);
    }
  }, [clientId, stopTurn]);

  // On load: reopen the last thread, or the newest stored one when this browser had none saved.
  useEffect(() => {
    let live = true;
    void refreshThreads(true).then((list) => {
      if (!live) return;
      if (!restored && list?.length && sendSeqRef.current === 0) openThread(list[0].thread_id);
    });
    if (restored) void loadThread(restored);
    return () => {
      live = false;
    };
    // Mount only: later thread switches go through openThread / newConversation.
  }, []);

  // Cancel in-flight requests on unmount.
  useEffect(() => () => {
    abortRef.current?.abort();
    loadRef.current?.abort();
  }, []);

  const closeDrawer = useCallback(() => setDrawerOpen(false), []);
  const toggleDrawer = () => {
    if (!drawerOpen) void refreshThreads(threads.length > 0);
    setDrawerOpen(!drawerOpen);
  };

  // ---------------------------------------------------------------------------------------------- send

  const ask = useCallback(
    async (text: string, opts: { addUser: boolean; activity?: string | null }) => {
      const question = text.trim().slice(0, INPUT_MAX);
      if (!question || abortRef.current) return;
      const { state: st, grid: g, places: p } = contextRef.current;
      const context = buildChatContext({ state: st, grid: g, places: p, question, activity: opts.activity ?? null });
      const threadId = threadRef.current;
      sendSeqRef.current++;
      loadRef.current?.abort();
      setDrawerOpen(false);
      if (opts.addUser) {
        setMessages((list) => [
          ...list,
          { id: messageId(), role: 'user', text: question, at: new Date().toISOString(), withContext: !!context },
        ]);
      }

      const controller = new AbortController();
      abortRef.current = controller;
      const turn: StreamingTurn = { text: '', tools: [], startedAt: Date.now() };
      setStreaming({ ...turn });
      // The LLM sends text in uneven chunks: reveal it smoothly, a few characters per animation frame (faster when
      // more is pending), and copy the turn into state at most once per frame.
      let frame = 0;
      let shown = 0;
      const tick = () => {
        frame = 0;
        if (abortRef.current !== controller) return;
        const backlog = turn.text.length - shown;
        if (backlog > 0) {
          shown += Math.max(1, Math.ceil(backlog / 20));
          // Never split a surrogate pair (emoji).
          const code = turn.text.charCodeAt(shown - 1);
          if (code >= 0xd800 && code <= 0xdbff) shown++;
        }
        setStreaming({ text: turn.text.slice(0, shown), tools: turn.tools.map((t) => ({ ...t })), startedAt: turn.startedAt });
        if (shown < turn.text.length) frame = requestAnimationFrame(tick);
      };
      const schedule = () => {
        if (!frame) frame = requestAnimationFrame(tick);
      };
      const handlers: StreamHandlers = {
        onToken: (t) => {
          turn.text += t;
          schedule();
        },
        onToolStart: (name) => {
          turn.tools.push({ name, status: 'running', preview: '' });
          schedule();
        },
        onToolEnd: (name, status, preview) => {
          for (let i = turn.tools.length - 1; i >= 0; i--) {
            if (turn.tools[i].name === name && turn.tools[i].status === 'running') {
              turn.tools[i] = { name, status, preview };
              break;
            }
          }
          schedule();
        },
      };

      try {
        let reply: ChatResponse;
        try {
          reply = await agentApi.streamChat(threadId, question, context, handlers, { signal: controller.signal });
        } catch (e) {
          // An agent-api without the streaming route (FastAPI 404): answer all at once instead.
          const noStream = e instanceof AgentError && e.status === 404 && e.kind === 'unavailable' && !turn.text && !turn.tools.length;
          if (!noStream) throw e;
          reply = await agentApi.chat(threadId, question, context, { signal: controller.signal });
        }
        setMessages((list) => [
          ...list,
          {
            id: messageId(),
            role: 'assistant',
            text: reply.answer.trim() || turn.text.trim() || '(El asistente no devolvió texto.)',
            at: reply.created_at || new Date().toISOString(),
            toolCalls: reply.tool_calls.length ? toStoredTools(reply.tool_calls) : undefined,
            latencyMs: reply.latency_ms,
          },
        ]);
        void refreshThreads(true);
        if (health.status !== 'ok') void checkHealth();
      } catch (e) {
        const aborted = e instanceof AgentError && e.kind === 'aborted';
        const extra: ChatMessage[] = [];
        if (turn.text.trim()) {
          extra.push({ id: messageId(), role: 'assistant', text: turn.text.trim(), at: new Date().toISOString(), partial: true });
        }
        if (!aborted) extra.push({ id: messageId(), role: 'error', text: errorText(e), at: new Date().toISOString() });
        // Aborted because the user switched or deleted the thread: nothing to add to the new one.
        if (extra.length && threadRef.current === threadId) setMessages((list) => [...list, ...extra]);
        if (!aborted && e instanceof AgentError && e.isUnavailable) setHealth({ status: 'down', reason: errorText(e) });
        if (turn.text.trim()) void refreshThreads(true);
      } finally {
        if (frame) cancelAnimationFrame(frame);
        if (abortRef.current === controller) abortRef.current = null;
        setStreaming(null);
      }
    },
    [health.status, checkHealth, refreshThreads],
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

  const recommend = (activity: { id: string; name: string }) => {
    const { state: st, grid: g, places: p } = contextRef.current;
    const point = resolveContextPoint({ state: st, grid: g, places: p });
    const where = point ? (point.named ? ` en ${shortName(point.name)}` : ' en el punto elegido del mapa') : '';
    const day = forecastDay(st.forecast);
    const when = day ? ` el ${longDay(day)}` : '';
    void ask(`¿Cuándo conviene ${activityPhrase(activity.id, activity.name)}${where}${when}?`, { addUser: true, activity: activity.id });
  };

  // Auto-grow the textarea up to about five lines.
  useEffect(() => {
    const el = inputRef.current;
    if (!el) return;
    el.style.height = 'auto';
    el.style.height = `${Math.min(el.scrollHeight, 112)}px`;
  }, [input]);

  // ---------------------------------------------------------------------------------------------- render

  const forecast = state.forecast;
  const selectedTime = forecast?.forecasts[state.selectedHourIndex]?.valid_time;
  const contextLabel = forecast
    ? [
      selectedTime ? `${limaDateLabel(selectedTime)} ${limaTimeLabel(selectedTime)}` : null,
      shortPlace(resolveContextPoint({ state, grid, places })?.name),
    ].filter(Boolean).join(' · ')
    : null;

  const down = health.status === 'down';
  const recommendDisabled = !hasFullGrid(forecast)
    ? 'Predice un pronóstico primero'
    : pending
      ? 'Espera a que termine la respuesta'
      : down
        ? 'El asistente no está disponible'
        : null;

  return (
    <section className={s.panel} aria-label="Asistente">
      <header className={s.header}>
        <div className={s.titleRow}>
          <span className={`${s.dot} ${s[`dot_${health.status}`]}`} title={healthTitle(health)} aria-hidden="true" />
          <h2 className={s.title}>Asistente</h2>
          <span className="visually-hidden">{healthTitle(health)}</span>
        </div>
        <div className={s.headerActions}>
          <button
            type="button"
            className={s.ghostButton}
            onClick={toggleDrawer}
            aria-expanded={drawerOpen}
            data-active={drawerOpen || undefined}
            title="Tus conversaciones anteriores"
          >
            <svg viewBox="0 0 16 16" width="13" height="13" aria-hidden="true">
              <path d="M2.5 4h11M2.5 8h11M2.5 12h7" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" />
            </svg>
            Conversaciones{threads.length ? ` (${threads.length})` : ''}
          </button>
          <button type="button" className={s.ghostButton} onClick={newConversation} title="Nueva conversación (la anterior queda en Conversaciones)" aria-label="Nueva conversación">
            <svg viewBox="0 0 16 16" width="13" height="13" aria-hidden="true">
              <path d="M8 3v10M3 8h10" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" />
            </svg>
            Nueva
          </button>
        </div>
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

      <div className={s.body}>
        <div className={s.list} ref={listRef} onScroll={onListScroll} aria-live="polite" aria-busy={pending}>
          {messages.length === 0 && !pending ? (
            <div className={s.empty}>
              {loadingThread ? (
                <p className={s.emptyText}>Cargando la conversación…</p>
              ) : (
                <>
                  <p className={s.emptyText}>
                    Pregunta por heladas, horas o lugares del pronóstico en pantalla, o pide una recomendación para tu
                    actividad.
                  </p>
                  <div className={s.chips}>
                    {SUGGESTIONS.map((q) => (
                      <button key={q} type="button" className={s.chip} disabled={pending} onClick={() => void ask(q, { addUser: true })}>
                        {q}
                      </button>
                    ))}
                  </div>
                </>
              )}
            </div>
          ) : null}

          {messages.map((m) => (
            <MessageBubble key={m.id} message={m} onRetry={m.role === 'error' ? () => retry(m.id) : undefined} disabled={pending} />
          ))}

          {streaming ? <StreamingBubble turn={streaming} elapsedMs={elapsed} /> : null}
        </div>

        {drawerOpen ? (
          <ThreadList
            threads={threads}
            status={threadsStatus}
            error={threadsError}
            current={thread}
            onSelect={openThread}
            onDelete={removeThread}
            onNew={newConversation}
            onRetry={() => void refreshThreads()}
            onClose={closeDrawer}
          />
        ) : null}
      </div>

      <form className={s.composer} onSubmit={submit}>
        <RecommendAction disabledReason={recommendDisabled} onRecommend={recommend} />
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
          {pending ? (
            <button type="button" className={`${s.send} ${s.stop}`} onClick={stopTurn} aria-label="Detener" title="Detener la respuesta">
              <svg viewBox="0 0 16 16" width="13" height="13" aria-hidden="true">
                <rect x="3.5" y="3.5" width="9" height="9" rx="1.5" fill="currentColor" />
              </svg>
            </button>
          ) : (
            <button type="submit" className={s.send} disabled={!input.trim()} aria-label="Enviar">
              <svg viewBox="0 0 16 16" width="15" height="15" aria-hidden="true">
                <path d="M2.5 8h10M8.5 3.5 13 8l-4.5 4.5" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" />
              </svg>
            </button>
          )}
        </div>
      </form>
    </section>
  );
}
