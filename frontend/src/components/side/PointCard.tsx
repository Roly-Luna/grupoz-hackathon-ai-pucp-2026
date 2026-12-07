/**
 * "Punto": place select (named places + the point clicked on the terrain), one info line (elevation, Tmín, frost)
 * and three stacked charts (T with the 0 °C line, RH, wind) from GET /point. Activity recommendations live in the
 * chat panel (the agent explains them).
 */

import { useEffect, useRef, useState } from 'react';
import { api, isInsideDomain, type PointResponse } from '../../api/index.ts';
import { latLonToPixel } from '../../data/index.ts';
import { int, num } from '../../lib/format.ts';
import { PANEL_TIMEOUT_MS, useCachedQuery } from '../../lib/query.ts';
import { useAssets } from '../../state/assets.tsx';
import { useStore } from '../../state/store.ts';
import ui from '../ui/ui.module.css';
import LineChart from './LineChart.tsx';
import { SERIES_COLORS, defaultPlace, placeAt, pointQueryKey, shortPlaceName } from './point.ts';
import s from './side.module.css';

const MAP_POINT = '__map__';

/** Caption row above each chart + the gap between charts, and the x-axis band of the last chart (px). */
const CAPTION_H = 20;
const X_AXIS_H = 30;

/** Plot heights of the three charts that fill `available` px (each clamped so they stay readable). */
function chartHeights(available: number): [number, number, number] {
  const pool = Math.max(0, available - 3 * CAPTION_H - X_AXIS_H);
  const clamp = (v: number) => Math.round(Math.max(52, Math.min(130, v)));
  return [clamp(pool * 0.36), clamp(pool * 0.3), clamp(pool * 0.34) + X_AXIS_H];
}

/** Height of an element, kept up to date. */
function useHeight<T extends HTMLElement>() {
  const ref = useRef<T>(null);
  const [height, setHeight] = useState(0);
  useEffect(() => {
    const el = ref.current;
    if (!el || typeof ResizeObserver === 'undefined') return;
    const observer = new ResizeObserver((entries) => {
      const h = entries[0]?.contentRect.height ?? 0;
      setHeight((prev) => (Math.abs(prev - h) > 1 ? h : prev));
    });
    observer.observe(el);
    return () => observer.disconnect();
  }, []);
  return [ref, height] as const;
}

export default function PointCard() {
  const { state, dispatch } = useStore();
  const { places, grid } = useAssets();
  const forecastId = state.forecast?.forecast_id ?? null;
  const target = state.selectedPoint ?? defaultPlace(places);
  const inside = isInsideDomain(target.lat, target.lon);
  const key = forecastId && inside ? pointQueryKey(forecastId, target) : null;
  const query = useCachedQuery<PointResponse>(key, () =>
    api.point(forecastId!, target.lat, target.lon, { timeoutMs: PANEL_TIMEOUT_MS }));
  const [hover, setHover] = useState<number | null>(null);
  const [chartsRef, chartsHeight] = useHeight<HTMLDivElement>();
  const [hT, hRh, hWind] = chartHeights(chartsHeight || 330);

  const place = placeAt(places, target);
  const data = forecastId ? query.data : undefined;
  const series = data?.series ?? [];
  const times = series.map((r) => r.valid_time);
  const active = Math.min(Math.max(0, state.selectedHourIndex), Math.max(0, times.length - 1));

  // While another point loads, `data` still holds the previous point (the charts dim): the info line must not show
  // its elevation, Tmín or frost badge under the new name.
  const fresh = query.status === 'loading' ? undefined : data;
  const freshSeries = fresh?.series ?? [];
  const elevation = fresh?.location.elevation_m
    ?? place?.elevationM
    ?? (grid ? latLonToPixel(grid, target.lat, target.lon)?.elevationM : undefined);
  const tMin = freshSeries.length ? Math.min(...freshSeries.map((r) => r.t_c)) : null;
  const frostIdx = freshSeries.flatMap((r, i) => (r.t_c < 0 ? [i] : []));
  const frostLabel = (i: number) => new Intl.DateTimeFormat('es-PE', { timeZone: 'America/Lima', hour: '2-digit', minute: '2-digit', hour12: false })
    .format(new Date(freshSeries[i].valid_time));

  const selectHour = (index: number) => dispatch({ type: 'selectHour', index });

  return (
    <section className={s.card} aria-labelledby="point-card-title">
      <div className={s.head}>
        <h2 id="point-card-title" className={s.title}>Punto</h2>
        <label className="visually-hidden" htmlFor="point-select">Lugar</label>
        <select
          id="point-select"
          className={s.select}
          value={place?.name ?? MAP_POINT}
          onChange={(e) => {
            const p = places.find((item) => item.name === e.target.value);
            if (p) dispatch({ type: 'selectPoint', point: { lat: p.lat, lon: p.lon } });
          }}
        >
          {!place ? (
            <option value={MAP_POINT}>
              Punto del mapa · {target.lat.toFixed(2)}, {target.lon.toFixed(2)}
            </option>
          ) : null}
          {places.map((p) => (
            <option key={p.name} value={p.name}>{shortPlaceName(p.name)}</option>
          ))}
        </select>
      </div>

      <div className={s.info}>
        <span className="tabular">{elevation !== undefined ? `${int(elevation)} m` : '—'}</span>
        {tMin !== null ? (
          <>
            <span className={s.sep} aria-hidden="true">·</span>
            <span className="tabular">Tmín {num(tMin)} °C</span>
          </>
        ) : null}
        {fresh ? (
          frostIdx.length > 0 ? (
            <span
              className={s.badge}
              data-tone="frost"
              title={`Bajo 0 °C a las ${frostIdx.map(frostLabel).join(', ')} (hora de Lima)`}
            >
              ❄ Helada {frostIdx.length} h · {frostLabel(frostIdx[0])}
              {frostIdx.length > 1 ? `–${frostLabel(frostIdx[frostIdx.length - 1])}` : ''}
            </span>
          ) : (
            <span className={s.badge} data-tone="ok">Sin helada</span>
          )
        ) : null}
      </div>

      <div ref={chartsRef} className={`${s.charts} ${query.status === 'loading' ? s.stale : ''}`}>
        {!forecastId ? (
          <p className={s.empty}>Predice para ver la evolución de este punto.</p>
        ) : !inside ? (
          <p className={s.empty}>Punto fuera de la malla de 3 km.</p>
        ) : !data ? (
          query.status === 'error' ? (
            <p className={s.empty}>
              No se pudo cargar la serie.{' '}
              <button type="button" className={s.retry} onClick={query.retry}>Reintentar</button>
            </p>
          ) : (
            <p className={s.empty}>
              <span className={ui.spinner} aria-hidden="true" /> Cargando serie…
            </p>
          )
        ) : (
          <>
            <LineChart
              title="Temperatura"
              unit="°C"
              times={times}
              series={[{ id: 't', name: 'Temperatura', values: series.map((r) => r.t_c), color: SERIES_COLORS.t }]}
              refLines={[{ value: 0, label: '0 °C', color: SERIES_COLORS.frost }]}
              includeInDomain={[0]}
              hoverIndex={hover}
              onHoverIndex={setHover}
              onSelectIndex={selectHour}
              activeIndex={active}
              showXAxis={false}
              height={hT}
            />
            <LineChart
              title="Humedad"
              unit="%"
              times={times}
              series={[{ id: 'rh', name: 'Humedad', values: series.map((r) => r.rh), color: SERIES_COLORS.rh }]}
              yMin={0}
              yMax={100}
              digits={0}
              hoverIndex={hover}
              onHoverIndex={setHover}
              onSelectIndex={selectHour}
              activeIndex={active}
              showXAxis={false}
              height={hRh}
            />
            <LineChart
              title="Viento"
              unit="m/s"
              times={times}
              series={[{ id: 'wind', name: 'Viento', values: series.map((r) => r.wind_speed_ms), color: SERIES_COLORS.wind }]}
              includeInDomain={[0]}
              hoverIndex={hover}
              onHoverIndex={setHover}
              onSelectIndex={selectHour}
              activeIndex={active}
              showXAxis
              height={hWind}
            />
          </>
        )}
      </div>
    </section>
  );
}
