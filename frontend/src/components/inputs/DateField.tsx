/**
 * Fecha: a button with the chosen day that opens a calendar popover where only the valid days are enabled, a quick
 * "Esta noche" pick from the live GFS, and a line under it that says where the GFS of the chosen day comes from.
 */

import { useEffect, useMemo, useRef, useState, type KeyboardEvent } from 'react';
import { defaultTargetTimes } from '../../data/index.ts';
import { useAssets } from '../../state/assets.tsx';
import { useStore } from '../../state/store.ts';
import Popover from '../ui/Popover.tsx';
import { addDays, shortDayLabel } from './format.ts';
import { CalendarIcon, ChevronIcon } from './icons.tsx';
import s from './Forecast.module.css';

const WEEKDAYS = ['L', 'M', 'M', 'J', 'V', 'S', 'D'];

const monthOf = (day: string) => day.slice(0, 7);

function monthDays(month: string): string[] {
  const [y, m] = month.split('-').map(Number);
  const count = new Date(Date.UTC(y, m, 0)).getUTCDate();
  return Array.from({ length: count }, (_, i) => `${month}-${String(i + 1).padStart(2, '0')}`);
}

/** "Julio 2024". */
function monthTitle(month: string): string {
  const name = new Date(`${month}-15T12:00:00Z`).toLocaleDateString('es-PE', { month: 'long', timeZone: 'UTC' });
  return `${name.charAt(0).toUpperCase()}${name.slice(1)} ${month.slice(0, 4)}`;
}

interface CalendarProps {
  validDays: readonly string[];
  value: string | null;
  onSelect: (day: string) => void;
  hint: string;
}

function Calendar({ validDays, value, onSelect, hint }: CalendarProps) {
  const valid = useMemo(() => new Set(validDays), [validDays]);
  const months = useMemo(() => [...new Set(validDays.map(monthOf))].sort(), [validDays]);
  const first = validDays[0] ?? '2024-07-03';
  const last = validDays[validDays.length - 1] ?? first;
  const [focused, setFocused] = useState<string>(value && valid.has(value) ? value : first);
  const [month, setMonth] = useState<string>(monthOf(focused));
  const keyNav = useRef(false);
  const gridRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!keyNav.current) return;
    keyNav.current = false;
    gridRef.current?.querySelector<HTMLButtonElement>(`[data-day="${focused}"]`)?.focus();
  }, [focused, month]);

  /** Next enabled day from `from` moving by `delta` days; stays put at the edges. */
  const step = (from: string, delta: number): string => {
    let day = addDays(from, delta);
    const dir = Math.sign(delta);
    for (let i = 0; i < 62; i++) {
      if (day < first || day > last) return from;
      if (valid.has(day)) return day;
      day = addDays(day, dir);
    }
    return from;
  };

  const onKeyDown = (e: KeyboardEvent<HTMLDivElement>) => {
    const moves: Record<string, number> = { ArrowLeft: -1, ArrowRight: 1, ArrowUp: -7, ArrowDown: 7, PageUp: -28, PageDown: 28 };
    let next: string | null = null;
    if (e.key in moves) next = step(focused, moves[e.key]);
    else if (e.key === 'Home') next = first;
    else if (e.key === 'End') next = last;
    if (!next) return;
    e.preventDefault();
    keyNav.current = true;
    setFocused(next);
    setMonth(monthOf(next));
  };

  const days = monthDays(month);
  const pad = (new Date(`${days[0]}T12:00:00Z`).getUTCDay() + 6) % 7; // Monday first
  const mi = months.indexOf(month);
  const title = monthTitle(month);

  const goMonth = (target: string | undefined) => {
    if (!target) return;
    setMonth(target);
    const firstValid = validDays.find((d) => monthOf(d) === target);
    if (firstValid) setFocused(firstValid);
  };

  return (
    <div className={s.calendar}>
      <div className={s.calHeader}>
        <button type="button" className={s.calNav} onClick={() => goMonth(months[mi - 1])} disabled={mi <= 0} aria-label="Mes anterior">
          ‹
        </button>
        <span className={s.calTitle} aria-live="polite">{title}</span>
        <button
          type="button"
          className={s.calNav}
          onClick={() => goMonth(months[mi + 1])}
          disabled={mi < 0 || mi >= months.length - 1}
          aria-label="Mes siguiente"
        >
          ›
        </button>
      </div>
      <div ref={gridRef} className={s.calGrid} role="group" aria-label={title} onKeyDown={onKeyDown}>
        {WEEKDAYS.map((w, i) => (
          <span key={i} className={s.calWeekday} aria-hidden="true">{w}</span>
        ))}
        {Array.from({ length: pad }, (_, i) => <span key={`pad-${i}`} />)}
        {days.map((d) => {
          const ok = valid.has(d);
          const selected = d === value;
          return (
            <button
              key={d}
              type="button"
              data-day={d}
              data-autofocus={d === focused ? '' : undefined}
              className={`${s.calDay} ${selected ? s.calDaySelected : ''}`}
              disabled={!ok}
              tabIndex={d === focused ? 0 : -1}
              aria-pressed={selected}
              aria-label={shortDayLabel(d)}
              title={ok ? undefined : 'Sin datos GFS para este día'}
              onClick={() => onSelect(d)}
            >
              {Number(d.slice(8))}
            </button>
          );
        })}
      </div>
      <p className={s.popHint}>{hint}</p>
    </div>
  );
}

/** "18:40" in Lima for an ISO UTC time. */
function limaClock(iso: string): string {
  return new Date(iso).toLocaleTimeString('es-PE', { hour: '2-digit', minute: '2-digit', hour12: false, timeZone: 'America/Lima' });
}

/** Where the GFS of the chosen day comes from: the live Open-Meteo download or the Jul–Aug 2024 archive. */
function SourceNote({ day }: { day: string | null }) {
  const { live, liveStatus, liveError } = useAssets();
  if (!day) return null;
  if (live?.days.includes(day)) {
    return (
      <span className={live.stale ? s.sourceWarn : s.sourceNote} title={live.warning ?? live.source}>
        <span className={s.liveDot} aria-hidden="true" />
        GFS de hoy (Open-Meteo) · descargado {limaClock(live.fetchedAt)}
        {live.stale ? ' · copia en caché' : ''}
      </span>
    );
  }
  return (
    <span className={s.sourceNote} title={liveStatus === 'error' ? `GFS en vivo no disponible: ${liveError}` : undefined}>
      Archivo GFS jul–ago 2024{liveStatus === 'error' ? ' · GFS en vivo no disponible' : ''}
    </span>
  );
}

export default function DateField() {
  const { state, dispatch } = useStore();
  const { meta, live, liveStatus } = useAssets();
  const isLive = !!state.day && !!live?.days.includes(state.day);
  const label = state.day ? shortDayLabel(state.day) : meta && liveStatus !== 'loading' ? 'Elige un día' : 'Cargando…';
  const tonight = live?.defaultDay && meta?.validDays.includes(live.defaultDay) ? live.defaultDay : null;
  const hint = live && live.days.length > 0
    ? `GFS de hoy (Open-Meteo): ${live.days.length} días · archivo: jul–ago 2024`
    : 'GFS real de jul–ago 2024 (archivo)';
  const select = (day: string) => {
    if (day !== state.day) dispatch({ type: 'setDay', day, targets: defaultTargetTimes(day) });
  };

  return (
    <div className={s.field}>
      <span className={s.fieldLabel} aria-hidden="true">Fecha</span>
      <Popover
        label="Elegir fecha"
        width={264}
        disabled={!meta}
        trigger={
          <>
            <CalendarIcon />
            <span className="visually-hidden">Fecha: </span>
            <span className={s.triggerValue}>{label}</span>
            {isLive ? <span className={s.liveTag}>En vivo</span> : null}
            <ChevronIcon />
          </>
        }
      >
        {(close) =>
          meta ? (
            <div className={s.datePop}>
              {tonight ? (
                <div className={s.quickRow}>
                  <button
                    type="button"
                    className={`${s.quick} ${state.day === tonight ? s.quickOn : ''}`}
                    onClick={() => {
                      select(tonight);
                      close();
                    }}
                    title="La noche que empieza hoy en Lima, con el GFS más reciente"
                  >
                    Esta noche · GFS de hoy
                  </button>
                </div>
              ) : null}
              <Calendar
                validDays={meta.validDays}
                value={state.day}
                hint={hint}
                onSelect={(day) => {
                  select(day);
                  close();
                }}
              />
            </div>
          ) : null
        }
      </Popover>
      <SourceNote day={state.day} />
    </div>
  );
}
