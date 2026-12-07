/** "Pronóstico" card: compact Fecha / Horas / ¿Y si…? fields, the model mode and the Predecir button. */

import type { ForecastMode } from '../../api/index.ts';
import { useStore } from '../../state/store.ts';
import Segmented from '../ui/Segmented.tsx';
import AdjustField from './AdjustField.tsx';
import DateField from './DateField.tsx';
import HoursField from './HoursField.tsx';
import PredictAction from './PredictAction.tsx';
import s from './Forecast.module.css';

const MODE_OPTIONS: { value: ForecastMode; label: string; title: string }[] = [
  { value: 'full', label: 'Completo', title: 'Completo: máxima precisión (por defecto).' },
  { value: 'fast', label: 'Rápido', title: 'Rápido: unas 3 veces más veloz, con mapas casi iguales.' },
];

function ModeToggle() {
  const { state, dispatch } = useStore();
  const names = new Set(state.features?.fastMode ? (state.features.modes ?? []).map((m) => m.name) : []);
  const options = MODE_OPTIONS.filter((o) => names.has(o.value));
  if (options.length < 2) return null;
  return (
    <div className={s.modeRow} title="Rápido: unas 3 veces más veloz, con mapas casi iguales.">
      <span className={s.fieldLabel}>Modo</span>
      <Segmented
        label="Modo del modelo"
        size="sm"
        options={options}
        value={state.mode}
        onChange={(mode) => dispatch({ type: 'setMode', mode })}
      />
    </div>
  );
}

export default function ForecastCard() {
  return (
    <section className={s.card} aria-labelledby="forecast-card-title">
      <h2 id="forecast-card-title" className={s.cardTitle}>Pronóstico</h2>
      <DateField />
      <HoursField />
      <AdjustField />
      <ModeToggle />
      <PredictAction />
    </section>
  );
}
