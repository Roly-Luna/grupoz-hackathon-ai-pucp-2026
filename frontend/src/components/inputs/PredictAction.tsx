/** The Predecir button with its one-line status: elapsed seconds while running, then "9 mapas 3 km en 6,2 s". */

import { useEffect, useState } from 'react';
import { useForecastActions } from '../../state/actions.ts';
import { useAssets } from '../../state/assets.tsx';
import { useStore } from '../../state/store.ts';
import ui from '../ui/ui.module.css';
import { WarnIcon } from './icons.tsx';
import s from './Forecast.module.css';

function useElapsed(startedAt: number | null): number {
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    if (startedAt === null) return;
    setNow(Date.now());
    const timer = window.setInterval(() => setNow(Date.now()), 250);
    return () => window.clearInterval(timer);
  }, [startedAt]);
  return startedAt === null ? 0 : Math.max(0, (now - startedAt) / 1000);
}

const seconds = (ms: number) => `${(ms / 1000).toLocaleString('es-PE', { maximumFractionDigits: 1, minimumFractionDigits: 1 })} s`;

export default function PredictAction() {
  const { state } = useStore();
  const { cube } = useAssets();
  const { predict, cancel } = useForecastActions();
  const loading = state.forecastStatus === 'loading';
  const elapsed = useElapsed(state.requestStartedAt);
  const { forecast, forecastError } = state;

  let blocker: string | null = null;
  if (!state.customRequest) {
    if (!cube) blocker = 'Cargando datos GFS…';
    else if (!state.day) blocker = 'Elige un día';
    else if (state.targets.length === 0) blocker = 'Elige al menos una hora';
  }

  let status = null;
  if (loading) {
    status = (
      <span className={s.statusLine} role="status">
        Calculando mapas de 3 km…
        <button type="button" className={s.linkBtn} onClick={cancel}>Cancelar</button>
      </span>
    );
  } else if (forecastError) {
    const detail = [forecastError.message, ...forecastError.errors].join('\n');
    status = (
      <span className={`${s.statusLine} ${s.textError}`} role="alert" title={detail}>
        <WarnIcon />
        <span className={s.ellipsis}>
          {forecastError.status === 422 ? 'Solicitud rechazada' : 'No se pudo predecir'}: {forecastError.message}
        </span>
      </span>
    );
  } else if (blocker) {
    status = <span className={s.statusLine}>{blocker}</span>;
  } else if (forecast) {
    const n = forecast.forecasts.length;
    status = (
      <span className={s.statusLine} aria-live="polite">
        <span>
          <strong className="tabular">{n}</strong> {n === 1 ? 'mapa' : 'mapas'} 3 km en{' '}
          <strong className={`tabular ${s.accent}`}>{seconds(forecast.latency_ms)}</strong>
        </span>
        {forecast.warnings.length > 0 ? (
          <span
            className={s.warnBadge}
            title={forecast.warnings.join('\n')}
            aria-label={`${forecast.warnings.length} avisos: ${forecast.warnings.join('. ')}`}
          >
            <WarnIcon />
            {forecast.warnings.length}
          </span>
        ) : null}
      </span>
    );
  }

  return (
    <div className={s.predict}>
      <button
        type="button"
        className={s.predictBtn}
        onClick={() => void predict()}
        disabled={loading || !!blocker}
        aria-busy={loading}
      >
        {loading ? <span className={ui.spinner} aria-hidden="true" /> : null}
        {loading ? `Prediciendo… ${elapsed.toFixed(0)} s` : 'Predecir'}
      </button>
      {status}
    </div>
  );
}
