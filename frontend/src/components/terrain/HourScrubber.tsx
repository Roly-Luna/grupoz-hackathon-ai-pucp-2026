/**
 * Compact hour scrubber: play / pause and one tick per predicted hour labelled in Lima local time (UTC-5).
 * Arrow keys, Home and End move between hours; the UTC hour is in each tick's tooltip and accessible name.
 */

import { useEffect, useRef, useState, type KeyboardEvent as ReactKeyboardEvent } from 'react';
import styles from './HourScrubber.module.css';

export interface HourScrubberProps {
  /** ISO UTC valid times, e.g. forecasts[i].valid_time. */
  times: string[];
  index: number;
  onChange: (index: number) => void;
  /** Optional per-hour flag that adds a small ice-blue dot to the tick (e.g. frost at the selected point). */
  frostMask?: boolean[] | undefined;
  /** Milliseconds per hour while playing (default 1400). */
  intervalMs?: number;
  disabled?: boolean;
  className?: string;
}

const LIMA_OFFSET_MS = 5 * 3600_000;
const pad = (n: number) => String(n).padStart(2, '0');
const WEEKDAYS = ['dom', 'lun', 'mar', 'mié', 'jue', 'vie', 'sáb'];
const MONTHS = ['ene', 'feb', 'mar', 'abr', 'may', 'jun', 'jul', 'ago', 'set', 'oct', 'nov', 'dic'];

function lima(iso: string) {
  const d = new Date(Date.parse(iso) - LIMA_OFFSET_MS);
  return { hour: d.getUTCHours(), day: d.getUTCDate(), month: d.getUTCMonth(), weekday: d.getUTCDay() };
}

function isNightLocal(iso: string): boolean {
  const h = lima(iso).hour;
  return h >= 18 || h < 6;
}

export default function HourScrubber({
  times,
  index,
  onChange,
  frostMask,
  intervalMs = 1400,
  disabled = false,
  className,
}: HourScrubberProps) {
  const [playing, setPlaying] = useState(false);
  const indexRef = useRef(index);
  const onChangeRef = useRef(onChange);
  indexRef.current = index;
  onChangeRef.current = onChange;
  const n = times.length;

  useEffect(() => {
    if (!playing || n < 2 || disabled) return;
    const id = window.setInterval(() => onChangeRef.current((indexRef.current + 1) % n), intervalMs);
    return () => window.clearInterval(id);
  }, [playing, n, intervalMs, disabled]);

  // Stop playing when the hours change (new forecast) or the scrubber is disabled.
  useEffect(() => setPlaying(false), [times, disabled]);

  const onKey = (e: ReactKeyboardEvent<HTMLDivElement>) => {
    if (disabled || n === 0) return;
    let next: number | null = null;
    if (e.key === 'ArrowRight') next = Math.min(n - 1, index + 1);
    else if (e.key === 'ArrowLeft') next = Math.max(0, index - 1);
    else if (e.key === 'Home') next = 0;
    else if (e.key === 'End') next = n - 1;
    if (next === null) return;
    e.preventDefault();
    setPlaying(false);
    onChange(next);
    e.currentTarget.querySelectorAll<HTMLButtonElement>('button[data-tick]')[next]?.focus();
  };

  const current = times[index];
  const cur = current ? lima(current) : null;
  const currentLabel = cur ? `${WEEKDAYS[cur.weekday]} ${cur.day} ${MONTHS[cur.month]}` : '';

  return (
    <div className={[styles.root, className ?? ''].filter(Boolean).join(' ')}>
      <button
        type="button"
        className={styles.play}
        onClick={() => setPlaying((p) => !p)}
        disabled={disabled || n < 2}
        aria-pressed={playing}
        aria-label={playing ? 'Pausar animación de horas' : 'Reproducir las horas en secuencia'}
        title={playing ? 'Pausar' : 'Reproducir'}
      >
        {playing ? (
          <svg viewBox="0 0 16 16" width="12" height="12" aria-hidden="true">
            <rect x="3" y="2.5" width="3.5" height="11" rx="1" fill="currentColor" />
            <rect x="9.5" y="2.5" width="3.5" height="11" rx="1" fill="currentColor" />
          </svg>
        ) : (
          <svg viewBox="0 0 16 16" width="12" height="12" aria-hidden="true">
            <path d="M4 2.8v10.4a.8.8 0 0 0 1.2.7l8.6-5.2a.8.8 0 0 0 0-1.4L5.2 2.1A.8.8 0 0 0 4 2.8Z" fill="currentColor" />
          </svg>
        )}
      </button>

      <div className={styles.track} role="group" aria-label="Hora del pronóstico (hora de Lima)" onKeyDown={onKey}>
        {times.map((iso, i) => {
          const l = lima(iso);
          const utc = new Date(iso).getUTCHours();
          const active = i === index;
          const frost = frostMask?.[i] === true;
          const night = isNightLocal(iso);
          const name = `${WEEKDAYS[l.weekday]} ${l.day} ${MONTHS[l.month]}, ${pad(l.hour)}:00 hora de Lima (${pad(utc)}:00 UTC)`;
          return (
            <button
              key={iso}
              type="button"
              data-tick
              className={[styles.tick, active ? styles.active : '', night ? styles.night : ''].filter(Boolean).join(' ')}
              onClick={() => {
                setPlaying(false);
                onChange(i);
              }}
              disabled={disabled}
              tabIndex={active ? 0 : -1}
              aria-pressed={active}
              aria-label={`${name}${frost ? ', helada' : ''}`}
              title={name}
            >
              <span className="tabular">{pad(l.hour)}:00</span>
              {frost && <span className={styles.frostDot} aria-hidden="true" />}
            </button>
          );
        })}
      </div>

      <span className={`${styles.current} tabular`} aria-live="polite">
        {currentLabel}
      </span>
    </div>
  );
}
