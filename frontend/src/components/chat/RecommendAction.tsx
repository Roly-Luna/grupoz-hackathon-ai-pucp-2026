/**
 * "Recomendación": an activity select (Spanish names of GET /v1/activities) and an "Obtener recomendación" button.
 * The button asks the agent "¿Cuándo conviene … en <lugar> el <día>?" with context.activity set, so the agent calls its
 * recommendation tool for the point and day on screen and the answer streams into the chat.
 */

import { useState } from 'react';
import { api, type ActivitiesResponse } from '../../api/index.ts';
import { useCachedQuery } from '../../lib/query.ts';
import s from './ChatPanel.module.css';

const ACTIVITY_KEY = 'andes3km.activity.v1';

/** Used until (or if) GET /v1/activities answers; same ids and names as the API. */
const FALLBACK: { id: string; name: string }[] = [
  { id: 'frost_protection', name: 'Protección de cultivos y ganado ante heladas' },
  { id: 'spraying', name: 'Fumigación y aplicación de agroquímicos' },
  { id: 'crop_drying', name: 'Secado al aire libre de granos y cosechas' },
  { id: 'drone_flight', name: 'Vuelos de dron' },
  { id: 'mountaineering', name: 'Ascenso y trekking de alta montaña' },
  { id: 'outdoor_works', name: 'Obras y vaciado de concreto' },
];

function storedActivity(): string {
  try {
    return globalThis.localStorage?.getItem(ACTIVITY_KEY) ?? 'frost_protection';
  } catch {
    return 'frost_protection';
  }
}

interface Props {
  /** Why the button is disabled (shown as its tooltip), or null when it can be used. */
  disabledReason: string | null;
  onRecommend: (activity: { id: string; name: string }) => void;
}

export default function RecommendAction({ disabledReason, onRecommend }: Props) {
  const query = useCachedQuery<ActivitiesResponse>('agent:activities', () => api.activities({ timeoutMs: 20_000 }));
  const activities = query.data?.activities.length
    ? query.data.activities.map((a) => ({ id: a.id as string, name: a.name, hint: a.looks_for }))
    : FALLBACK.map((a) => ({ ...a, hint: '' }));
  const [chosen, setChosen] = useState<string>(storedActivity);
  const current = activities.find((a) => a.id === chosen) ?? activities[0];

  const choose = (id: string) => {
    setChosen(id);
    try {
      globalThis.localStorage?.setItem(ACTIVITY_KEY, id);
    } catch {
      // Preference only.
    }
  };

  return (
    <div className={s.recommend} data-testid="chat-recommend">
      <label className="visually-hidden" htmlFor="chat-activity">Actividad para la recomendación</label>
      <select
        id="chat-activity"
        className={s.recommendSelect}
        value={current.id}
        onChange={(e) => choose(e.target.value)}
        title={current.hint ? `${current.name}: ${current.hint}` : current.name}
      >
        {activities.map((a) => (
          <option key={a.id} value={a.id}>{a.name}</option>
        ))}
      </select>
      <button
        type="button"
        className={s.recommendButton}
        disabled={disabledReason !== null}
        title={disabledReason ?? 'El asistente calcula las mejores horas para esta actividad en el punto y día en pantalla'}
        onClick={() => onRecommend({ id: current.id, name: current.name })}
      >
        Obtener recomendación
      </button>
    </div>
  );
}
