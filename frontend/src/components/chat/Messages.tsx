/** Message bubbles of the chat: user, error, finished assistant answer, and the assistant turn being streamed. */

import { toolLabel, seconds, type ChatMessage, type LiveTool, type StreamingTurn } from './chatModel.ts';
import Markdown from './Markdown.tsx';
import s from './ChatPanel.module.css';

export function MessageBubble({ message, onRetry, disabled }: { message: ChatMessage; onRetry?: (() => void) | undefined; disabled: boolean }) {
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
        {tools.length || message.latencyMs != null || message.partial ? (
          <div className={s.footer}>
            {tools.length ? (
              <details className={s.tools}>
                <summary>Herramientas usadas ({tools.length})</summary>
                <ul>
                  {tools.map((t, i) => (
                    <li key={`${t.name}-${i}`}>
                      <div className={s.toolHead}>
                        <span>{toolLabel(t.name, t.status)}</span>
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
            {message.partial ? <span className={s.meta}>Respuesta interrumpida</span> : null}
            {message.latencyMs != null ? <span className={s.meta} data-testid="chat-latency">{seconds(message.latencyMs)}</span> : null}
          </div>
        ) : null}
      </div>
    </div>
  );
}

function ToolChip({ tool }: { tool: LiveTool }) {
  return (
    <span className={s.toolChip} data-status={tool.status} title={tool.preview || tool.name}>
      {tool.status === 'running' ? (
        <span className={s.chipSpinner} aria-hidden="true" />
      ) : (
        <span className={s.chipIcon} aria-hidden="true">{tool.status === 'success' ? '✓' : '!'}</span>
      )}
      {toolLabel(tool.name, tool.status)}
    </span>
  );
}

/** Closes a "**" or "`" left open by a half-received answer, so it renders as bold/code instead of raw marks. */
function closeOpenMarks(text: string): string {
  let out = text;
  if ((out.match(/\*\*/g)?.length ?? 0) % 2 === 1) out = out.endsWith('**') ? out.slice(0, -2) : `${out}**`;
  if ((out.match(/`/g)?.length ?? 0) % 2 === 1) out = out.endsWith('`') ? out.slice(0, -1) : `${out}\``;
  return out;
}

/** The assistant turn while it streams: live tool chips, the text so far with a caret, the elapsed seconds. */
export function StreamingBubble({ turn, elapsedMs }: { turn: StreamingTurn; elapsedMs: number }) {
  const waiting = !turn.text;
  return (
    <div className={`${s.row} ${s.rowAssistant}`} data-message-role="streaming">
      <div className={`${s.bubble} ${s.bubbleAssistant} ${s.streaming}`} aria-busy="true">
        {turn.tools.length ? (
          <div className={s.toolChips}>
            {turn.tools.map((t, i) => <ToolChip key={`${t.name}-${i}`} tool={t} />)}
          </div>
        ) : null}
        {waiting ? (
          <div className={s.typing} aria-label="El asistente está pensando">
            <span className={s.typingDots} aria-hidden="true"><i /><i /><i /></span>
            <span className={s.meta}>{seconds(elapsedMs)}</span>
          </div>
        ) : (
          <div className={s.streamText}>
            <Markdown text={closeOpenMarks(turn.text)} />
          </div>
        )}
      </div>
    </div>
  );
}
