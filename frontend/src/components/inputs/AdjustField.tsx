/** Ajustes "¿Y si…?": a button with the scenario summary that opens a popover with ΔT and the wind factor. */

import { isAdjusted, useStore, type Adjust } from '../../state/store.ts';
import Popover from '../ui/Popover.tsx';
import { signed } from './format.ts';
import { ChevronIcon, SlidersIcon } from './icons.tsx';
import Slider from './Slider.tsx';
import s from './Forecast.module.css';

const times = (v: number) => `×${v.toLocaleString('es-PE', { minimumFractionDigits: 1, maximumFractionDigits: 1 })}`;

/** "Sin cambios", "−3 °C", "viento ×1,5" or both. */
export function adjustSummary(adjust: Adjust): string {
  if (!isAdjusted(adjust)) return 'Sin cambios';
  const parts: string[] = [];
  const dT = adjust.dT + adjust.nightDT;
  if (adjust.dT !== 0) parts.push(`${signed(adjust.dT)} °C`);
  else if (dT !== 0) parts.push(`noche ${signed(adjust.nightDT)} °C`);
  if (adjust.windMul !== 1) parts.push(`viento ${times(adjust.windMul)}`);
  if (adjust.rhMul !== 1) parts.push(`HR ${times(adjust.rhMul)}`);
  return parts.join(' · ');
}

export default function AdjustField() {
  const { state, dispatch } = useStore();
  const { adjust } = state;
  const changed = isAdjusted(adjust);

  return (
    <div className={s.field}>
      <span className={s.fieldLabel} aria-hidden="true">
        ¿Y si…? <span className={s.fieldLabelHint}>escenario</span>
      </span>
      <Popover
        label="Ajustar escenario"
        width={272}
        trigger={
          <>
            <SlidersIcon />
            <span className="visually-hidden">Escenario: </span>
            <span className={`${s.triggerValue} ${changed ? s.triggerChanged : ''}`}>{adjustSummary(adjust)}</span>
            <ChevronIcon />
          </>
        }
      >
        {(close) => (
          <div className={s.adjustPop}>
            <p className={s.popHint}>Modifica el GFS real antes de predecir.</p>
            <Slider
              label="Temperatura"
              value={adjust.dT}
              min={-6}
              max={6}
              step={0.5}
              neutral={0}
              format={(v) => `${signed(v)} °C`}
              onChange={(dT) => dispatch({ type: 'setAdjust', adjust: { dT } })}
              autoFocus
            />
            <Slider
              label="Viento"
              value={adjust.windMul}
              min={0}
              max={2}
              step={0.1}
              neutral={1}
              format={times}
              onChange={(windMul) => dispatch({ type: 'setAdjust', adjust: { windMul } })}
            />
            <div className={s.popFooter}>
              <button type="button" className={s.linkBtn} disabled={!changed} onClick={() => dispatch({ type: 'resetAdjust' })}>
                Restablecer
              </button>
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
