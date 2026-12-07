/** One line under the charts: the API's recommendation for an activity at the selected point. */

import { useState } from 'react';
import { api, type ActivityId, type RecommendationsResponse } from '../../api/index.ts';
import { localDay, localTime } from '../../lib/format.ts';
import { PANEL_TIMEOUT_MS, useCachedQuery } from '../../lib/query.ts';
import type { LatLon } from '../../state/store.ts';
import { pointKey } from './point.ts';
import s from './side.module.css';

const ACTIVITIES: { id: ActivityId; label: string }[] = [
  { id: 'frost_protection', label: 'Heladas' },
  { id: 'spraying', label: 'Fumigar' },
  { id: 'crop_drying', label: 'Secado' },
  { id: 'drone_flight', label: 'Dron' },
  { id: 'mountaineering', label: 'Trekking' },
  { id: 'outdoor_works', label: 'Obras' },
];

const ACTIVITY_KEY = 'andes3km.activity.v1';

function storedActivity(): ActivityId {
  try {
    const value = globalThis.localStorage?.getItem(ACTIVITY_KEY);
    return ACTIVITIES.some((a) => a.id === value) ? (value as ActivityId) : 'frost_protection';
  } catch {
    return 'frost_protection';
  }
}

type Tone = 'ok' | 'warn' | 'bad' | 'frost';

/** Short headline and tone from the response (the full Spanish sentence goes in the tooltip). */
function headline(data: RecommendationsResponse): { text: string; tone: Tone } {
  if (data.activity.id === 'frost_protection') {
    if (data.act_before_local) return { text: `Helada: proteger antes de las ${localTime(data.act_before_local)}`, tone: 'frost' };
    return data.avoid.length > 0
      ? { text: `Riesgo de helada a las ${localTime(data.avoid[0].local_time)}`, tone: 'warn' }
      : { text: 'Sin riesgo de helada', tone: 'ok' };
  }
  const best = data.best_windows[0];
  if (!best) return { text: 'Ningún horario apto', tone: 'bad' };
  const start = localTime(best.start_local);
  const end = localTime(best.end_local);
  const span = best.start_local === best.end_local ? `${start} (${localDay(best.start_local).replace(/\./g, '')})` : `${start}–${end}`;
  return best.quality === 'good' ? { text: `Mejor: ${span}`, tone: 'ok' } : { text: `Aceptable: ${span}`, tone: 'warn' };
}

export default function RecommendationLine({ forecastId, point }: { forecastId: string | null; point: LatLon | null }) {
  const [activity, setActivity] = useState<ActivityId>(storedActivity);
  const key = forecastId && point ? `recs:${forecastId}:${pointKey(point)}:${activity}` : null;
  const query = useCachedQuery<RecommendationsResponse>(key, () =>
    api.recommendations(forecastId!, point!.lat, point!.lon, activity, { timeoutMs: PANEL_TIMEOUT_MS }));

  const choose = (id: ActivityId) => {
    setActivity(id);
    try {
      globalThis.localStorage?.setItem(ACTIVITY_KEY, id);
    } catch {
      // Preference only.
    }
  };

  let content;
  if (!forecastId) content = <span className={s.recMuted}>Recomendación tras predecir</span>;
  else if (query.status === 'error' && !query.data) {
    content = (
      <button type="button" className={s.recRetry} onClick={query.retry}>
        No disponible · reintentar
      </button>
    );
  } else if (!query.data || query.status === 'loading') content = <span className={s.recMuted}>Consultando…</span>;
  else {
    const { text, tone } = headline(query.data);
    content = (
      <span className={s.recText} data-tone={tone} title={query.data.summary}>
        {text}
      </span>
    );
  }

  return (
    <div className={s.rec} data-testid="recommendation">
      <label className="visually-hidden" htmlFor="rec-activity">Actividad</label>
      <select
        id="rec-activity"
        className={s.recSelect}
        value={activity}
        onChange={(e) => choose(e.target.value as ActivityId)}
      >
        {ACTIVITIES.map((a) => (
          <option key={a.id} value={a.id}>{a.label}</option>
        ))}
      </select>
      {content}
    </div>
  );
}
