/**
 * "Conversaciones": drawer over the message list with this browser's threads (GET /v1/threads?client_id=), newest
 * first. Click one to reopen it, the trash icon deletes it (with an inline confirmation), "Nueva conversación" starts
 * another. The current thread is highlighted.
 */

import { useEffect, useRef, useState } from 'react';
import type { ThreadSummary } from '../../api/agent.ts';
import { relativeDate } from './chatModel.ts';
import s from './ChatPanel.module.css';

export type ThreadsStatus = 'idle' | 'loading' | 'ok' | 'error';

/** The stored answer preview without Markdown marks, for the tooltip ("**Sí**, …" -> "Sí, …"). */
function plainPreview(text: string): string {
  return text.replace(/[*`#>_]+/g, '').replace(/\s+/g, ' ').trim();
}

interface Props {
  threads: ThreadSummary[];
  status: ThreadsStatus;
  error: string | null;
  current: string;
  onSelect: (threadId: string) => void;
  onDelete: (threadId: string) => Promise<void>;
  onNew: () => void;
  onRetry: () => void;
  onClose: () => void;
}

export default function ThreadList({ threads, status, error, current, onSelect, onDelete, onNew, onRetry, onClose }: Props) {
  const [confirming, setConfirming] = useState<string | null>(null);
  const [deleting, setDeleting] = useState<string | null>(null);
  const ref = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    ref.current?.focus();
  }, []);

  useEffect(() => {
    const onKey = (e: globalThis.KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    document.addEventListener('keydown', onKey);
    return () => document.removeEventListener('keydown', onKey);
  }, [onClose]);

  const remove = async (id: string) => {
    setDeleting(id);
    try {
      await onDelete(id);
    } finally {
      setDeleting(null);
      setConfirming(null);
    }
  };

  const now = Date.now();

  return (
    <div className={s.drawer} ref={ref} tabIndex={-1} role="dialog" aria-label="Conversaciones" data-testid="thread-list">
      <div className={s.drawerHead}>
        <span className={s.drawerTitle}>Conversaciones</span>
        <button type="button" className={s.ghostButton} onClick={onNew}>
          <svg viewBox="0 0 16 16" width="12" height="12" aria-hidden="true">
            <path d="M8 3v10M3 8h10" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" />
          </svg>
          Nueva conversación
        </button>
      </div>

      <div className={s.drawerBody}>
        {status === 'loading' && !threads.length ? <p className={s.drawerNote}>Cargando conversaciones…</p> : null}
        {status === 'error' ? (
          <p className={s.drawerNote}>
            {error ?? 'No se pudo cargar el historial.'}{' '}
            <button type="button" className={s.linkButton} onClick={onRetry}>Reintentar</button>
          </p>
        ) : null}
        {status === 'ok' && !threads.length ? (
          <p className={s.drawerNote}>Aún no hay conversaciones guardadas. Haz una pregunta para empezar.</p>
        ) : null}

        <ul className={s.threadList}>
          {threads.map((t) => {
            const active = t.thread_id === current;
            return (
              <li key={t.thread_id} className={s.threadItem} data-active={active || undefined}>
                {confirming === t.thread_id ? (
                  <div className={s.threadConfirm}>
                    <span>¿Borrar esta conversación?</span>
                    <button
                      type="button"
                      className={s.dangerButton}
                      onClick={() => void remove(t.thread_id)}
                      disabled={deleting === t.thread_id}
                    >
                      {deleting === t.thread_id ? 'Borrando…' : 'Borrar'}
                    </button>
                    <button type="button" className={s.linkButton} onClick={() => setConfirming(null)} disabled={deleting === t.thread_id}>
                      Cancelar
                    </button>
                  </div>
                ) : (
                  <>
                    <button
                      type="button"
                      className={s.threadButton}
                      onClick={() => onSelect(t.thread_id)}
                      aria-current={active ? 'true' : undefined}
                      title={plainPreview(t.last_message_preview || t.title)}
                    >
                      <span className={s.threadTitle}>{t.title || 'Conversación sin título'}</span>
                      <span className={s.threadMeta}>
                        {relativeDate(t.updated_at || t.created_at, now)}
                        {' · '}
                        {t.message_count} {t.message_count === 1 ? 'mensaje' : 'mensajes'}
                        {active ? ' · actual' : ''}
                      </span>
                    </button>
                    <button
                      type="button"
                      className={s.iconButton}
                      onClick={() => setConfirming(t.thread_id)}
                      aria-label={`Borrar la conversación "${t.title}"`}
                      title="Borrar conversación"
                    >
                      <svg viewBox="0 0 16 16" width="13" height="13" aria-hidden="true">
                        <path
                          d="M3 4.5h10M6.5 4.5V3h3v1.5M4.5 4.5l.6 8.5h5.8l.6-8.5"
                          fill="none"
                          stroke="currentColor"
                          strokeWidth="1.3"
                          strokeLinecap="round"
                          strokeLinejoin="round"
                        />
                      </svg>
                    </button>
                  </>
                )}
              </li>
            );
          })}
        </ul>
      </div>
    </div>
  );
}
