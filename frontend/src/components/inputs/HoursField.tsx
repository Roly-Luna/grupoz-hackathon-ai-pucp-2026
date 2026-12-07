/** Horas: a button with the chosen hours that opens a popover of hour chips (local + UTC) and quick picks. */

import { defaultTargetTimes, isNightUtc } from '../../data/index.ts';
import { useStore } from '../../state/store.ts';
import Popover from '../ui/Popover.tsx';
import { limaHour, limaShortDay, utcHour } from './format.ts';
import { ChevronIcon, ClockIcon, MoonIcon } from './icons.tsx';
import s from './Forecast.module.css';

/** The hours of day D the API can predict (D 00Z .. D+1 00Z every 3 h, filtered by the model's target hours). */
export function predictableHours(day: string | null, allowedUtc: readonly number[]): string[] {
  if (!day) return [];
  const allowed = new Set(allowedUtc);
  return defaultTargetTimes(day).filter((t) => allowed.has(new Date(t).getUTCHours()));
}

/** The first night of the window: local 19:00 .. 07:00 (D 00Z .. D 12Z). */
function nightHours(day: string, hours: readonly string[]): string[] {
  const end = Date.parse(`${day}T12:00:00Z`);
  return hours.filter((t) => Date.parse(t) <= end);
}

const sameSet = (a: readonly string[], b: readonly string[]) => a.length === b.length && a.every((x) => b.includes(x));

export default function HoursField() {
  const { state, dispatch } = useStore();
  const hours = predictableHours(state.day, state.features?.domain.targetHoursUtc ?? [0, 3, 6, 9, 12, 15, 18, 21]);
  const chosen = hours.filter((h) => state.targets.includes(h));
  const night = state.day ? nightHours(state.day, hours) : [];

  const summary = chosen.length === 0
    ? 'Ninguna hora'
    : `${chosen.length} ${chosen.length === 1 ? 'hora' : 'horas'} · ${limaHour(chosen[0])}${chosen.length > 1 ? ` → ${limaHour(chosen[chosen.length - 1])}` : ''}`;

  const set = (targets: string[]) => dispatch({ type: 'setTargets', targets });
  const toggle = (iso: string) => set(state.targets.includes(iso) ? state.targets.filter((t) => t !== iso) : [...state.targets, iso]);

  return (
    <div className={s.field}>
      <span className={s.fieldLabel} aria-hidden="true">
        Horas <span className={s.fieldLabelHint}>hora de Lima</span>
      </span>
      <Popover
        label="Elegir horas"
        width={288}
        disabled={!state.day}
        trigger={
          <>
            <ClockIcon />
            <span className="visually-hidden">Horas: </span>
            <span className={`${s.triggerValue} ${chosen.length === 0 ? s.triggerWarn : ''}`}>{summary}</span>
            <ChevronIcon />
          </>
        }
      >
        {(close) => (
          <div className={s.hoursPop}>
            <div className={s.quickRow}>
              <button
                type="button"
                className={`${s.quick} ${sameSet(chosen, hours) ? s.quickOn : ''}`}
                onClick={() => set(hours)}
                data-autofocus=""
              >
                Todas
              </button>
              <button
                type="button"
                className={`${s.quick} ${sameSet(chosen, night) && night.length > 0 ? s.quickOn : ''}`}
                onClick={() => set(night)}
                title="Noche local 19:00 → 07:00"
              >
                Noche
              </button>
              <button type="button" className={s.quick} onClick={() => set([])} disabled={chosen.length === 0}>
                Ninguna
              </button>
            </div>
            <div className={s.hourGrid} role="group" aria-label="Horas a predecir">
              {hours.map((iso) => {
                const on = state.targets.includes(iso);
                const isNight = isNightUtc(iso);
                return (
                  <button
                    key={iso}
                    type="button"
                    className={`${s.hourChip} ${on ? s.hourChipOn : ''}`}
                    aria-pressed={on}
                    onClick={() => toggle(iso)}
                    aria-label={`${limaHour(iso)} hora de Lima, ${limaShortDay(iso)} (${utcHour(iso)} UTC)`}
                  >
                    <span className={s.hourLocal}>
                      {isNight ? <MoonIcon /> : null}
                      {limaHour(iso)}
                    </span>
                    <span className={s.hourMeta}>
                      {limaShortDay(iso)} · {utcHour(iso)}
                    </span>
                  </button>
                );
              })}
            </div>
            <div className={s.popFooter}>
              <span className={chosen.length === 0 ? s.textWarn : s.popHint}>
                {chosen.length === 0 ? 'Elige al menos una hora' : `${chosen.length} de ${hours.length}`}
              </span>
              <button type="button" className={s.doneBtn} onClick={close}>
                Listo
              </button>
            </div>
          </div>
        )}
      </Popover>
    </div>
  );
}
