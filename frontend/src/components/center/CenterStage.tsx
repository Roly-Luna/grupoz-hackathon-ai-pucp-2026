/**
 * Center hero: compact header (variable, view, display settings), the 3D terrain, the hour scrubber and a strip of
 * story numbers for the selected hour (IA 3 km vs GFS 27 km). Reads and writes the shared store; no props.
 */

import { useCallback, useEffect, useMemo, useState } from 'react';
import { isNightUtc, latLonToPixel, WRF_COLS } from '../../data/index.ts';
import { useAssets } from '../../state/assets.tsx';
import { getField, getGfsField, getGfsWind, getValidTime, getWind } from '../../state/selectors.ts';
import { useStore, type FieldVariable, type ViewMode } from '../../state/store.ts';
import { EXAGGERATION_RANGE, HourScrubber, Terrain3D } from '../terrain/index.ts';
import Popover from '../ui/Popover.tsx';
import Segmented, { type SegmentOption } from '../ui/Segmented.tsx';
import { belowZeroShare, distinctCells, formatNumber, formatSigned, minOf } from './kpis.ts';
import { useFrostProbability } from './useFrostProbability.ts';
import styles from './CenterStage.module.css';

type CenterVariable = FieldVariable | 'frostp';

const VIEWS: readonly SegmentOption<ViewMode>[] = [
  { value: 'gfs', label: 'GFS 27 km', title: 'La entrada gratuita: un valor cada 27 km' },
  { value: 'ia', label: 'IA 3 km', title: 'La salida de la IA: detalle de 3 km' },
  { value: 'split', label: 'Comparar', title: 'Cortina: GFS a la izquierda, IA a la derecha' },
];

function GearIcon() {
  return (
    <svg viewBox="0 0 16 16" width="15" height="15" aria-hidden="true">
      <path
        fill="currentColor"
        d="M9.4 1.2a.6.6 0 0 0-.6-.5H7.2a.6.6 0 0 0-.6.5l-.2 1.5c-.5.2-.9.4-1.3.7l-1.4-.6a.6.6 0 0 0-.7.3l-.8 1.4a.6.6 0 0 0 .1.7l1.2.9a5 5 0 0 0 0 1.5l-1.2 1a.6.6 0 0 0-.1.7l.8 1.4c.1.3.4.4.7.3l1.4-.6c.4.3.8.5 1.3.7l.2 1.5c0 .3.3.5.6.5h1.6c.3 0 .6-.2.6-.5l.2-1.5c.5-.2.9-.4 1.3-.7l1.4.6c.3.1.6 0 .7-.3l.8-1.4a.6.6 0 0 0-.1-.7l-1.2-1a5 5 0 0 0 0-1.5l1.2-.9a.6.6 0 0 0 .1-.7l-.8-1.4a.6.6 0 0 0-.7-.3l-1.4.6c-.4-.3-.8-.5-1.3-.7l-.2-1.5ZM8 10.4a2.4 2.4 0 1 1 0-4.8 2.4 2.4 0 0 1 0 4.8Z"
      />
    </svg>
  );
}

interface KpiProps {
  label: string;
  value: string;
  unit?: string;
  sub: string;
  tone?: 'frost' | 'accent' | undefined;
  title?: string;
  testId: string;
}

function Kpi({ label, value, unit, sub, tone, title, testId }: KpiProps) {
  return (
    <div className={styles.kpi} title={title} data-testid={testId}>
      <span className={styles.kpiLabel}>{label}</span>
      <span className={`${styles.kpiValue} ${tone ? styles[tone] : ''} tabular`}>
        {value}
        {unit && <small>{unit}</small>}
      </span>
      <span className={`${styles.kpiSub} tabular`}>{sub}</span>
    </div>
  );
}

export default function CenterStage() {
  const { state, dispatch } = useStore();
  const { grid, places, cube } = useAssets();
  const { forecast, selectedHourIndex: hour, variable, view, exaggeration, showWind, forecastAdjust, features } = state;
  const loading = state.forecastStatus === 'loading';

  const frostAvailable = !!features?.frost;
  const [frostView, setFrostView] = useState(false);
  useEffect(() => {
    if (!frostAvailable) setFrostView(false);
  }, [frostAvailable]);
  const shown: CenterVariable = frostView ? 'frostp' : variable;

  const variables = useMemo<readonly SegmentOption<CenterVariable>[]>(
    () => [
      { value: 't', label: 'Temperatura' },
      { value: 'rh', label: 'Humedad' },
      { value: 'wind', label: 'Viento' },
      ...(frostAvailable ? [{ value: 'frostp' as const, label: 'Prob. helada', title: 'Probabilidad de T < 0 °C' }] : []),
    ],
    [frostAvailable],
  );

  const validTime = getValidTime(forecast, hour);
  const sentAdjust = useMemo(
    () => (forecastAdjust && validTime ? { ...forecastAdjust, night: isNightUtc(validTime) } : undefined),
    [forecastAdjust, validTime],
  );

  // ---- fields on the terrain
  const tHour = useMemo(() => getField(forecast, 't', hour), [forecast, hour]);
  const frost = useFrostProbability(forecast, validTime, features, frostView, tHour);
  const modelField = useMemo(() => getField(forecast, variable, hour), [forecast, variable, hour]);
  const field = frostView ? frost.field : modelField;
  const gfsField = useMemo(
    () => (forecast && !frostView ? getGfsField(cube, grid, validTime, variable, sentAdjust) : null),
    [forecast, frostView, cube, grid, validTime, variable, sentAdjust],
  );
  const effectiveView: ViewMode = forecast && !frostView ? view : 'ia';

  const wind = useMemo(() => {
    if (!showWind || !forecast) return null;
    return effectiveView === 'gfs'
      ? getGfsWind(cube, grid, validTime, forecastAdjust?.windMul ?? 1)
      : getWind(forecast, hour);
  }, [showWind, forecast, effectiveView, cube, grid, validTime, forecastAdjust, hour]);

  // ---- story numbers of the hour (always temperature: the frost story)
  const tIa = useMemo(() => getField(forecast, 't', hour), [forecast, hour]);
  const tGfs = useMemo(
    () => (forecast ? getGfsField(cube, grid, validTime, 't', sentAdjust) : null),
    [forecast, cube, grid, validTime, sentAdjust],
  );
  const kpi = useMemo(
    () => ({
      minIa: minOf(tIa),
      minGfs: minOf(tGfs),
      frostIa: belowZeroShare(tIa),
      frostGfs: belowZeroShare(tGfs),
      cells: distinctCells(grid?.nearestGfsFlat),
    }),
    [tIa, tGfs, grid],
  );

  // ---- hours with frost at the selected point (small dot on the scrubber ticks)
  const times = useMemo(() => forecast?.forecasts.map((f) => f.valid_time) ?? [], [forecast]);
  const point = state.selectedPoint;
  const frostMask = useMemo(() => {
    if (!forecast || !grid || !point) return undefined;
    const px = latLonToPixel(grid, point.lat, point.lon);
    if (!px) return undefined;
    return forecast.forecasts.map((_, i) => {
      const t = getField(forecast, 't', i)?.[px.row * WRF_COLS + px.col];
      return t !== undefined && t < 0;
    });
  }, [forecast, grid, point]);

  const onPick = useCallback((lat: number, lon: number) => dispatch({ type: 'selectPoint', point: { lat, lon } }), [dispatch]);
  const onHour = useCallback((index: number) => dispatch({ type: 'selectHour', index }), [dispatch]);
  const onVariable = useCallback(
    (v: CenterVariable) => {
      if (v === 'frostp') {
        setFrostView(true);
        return;
      }
      setFrostView(false);
      dispatch({ type: 'setVariable', variable: v });
    },
    [dispatch],
  );

  const latencyS = forecast ? forecast.latency_ms / 1000 : null;
  const maps = forecast?.forecasts.length ?? 0;
  const pixels = grid ? grid.demFlat.length : 2450;

  return (
    <section className={styles.stage} aria-label="Terreno 3D">
      <header className={styles.header}>
        <Segmented label="Variable" size="sm" options={variables} value={shown} onChange={onVariable} disabled={!forecast} />
        <Segmented
          label="Vista"
          size="sm"
          options={VIEWS}
          value={effectiveView}
          onChange={(v) => dispatch({ type: 'setView', view: v })}
          disabled={!forecast || frostView}
        />
        <span className={styles.spacer} />
        <Popover
          label="Ajustes de la vista 3D"
          title="Ajustes de la vista"
          align="end"
          width={240}
          triggerClassName={styles.gear}
          trigger={<GearIcon />}
        >
          {() => (
            <div className={styles.settings}>
              <label className={styles.setting}>
                <span>
                  Relieve <b className="tabular">×{exaggeration}</b>
                </span>
                <input
                  type="range"
                  min={EXAGGERATION_RANGE.min}
                  max={EXAGGERATION_RANGE.max}
                  step={EXAGGERATION_RANGE.step}
                  value={exaggeration}
                  onChange={(e) => dispatch({ type: 'setExaggeration', value: Number(e.target.value) })}
                  aria-valuetext={`${exaggeration} veces`}
                  data-autofocus
                />
              </label>
              <label className={styles.check}>
                <input
                  type="checkbox"
                  checked={showWind}
                  disabled={!forecast}
                  onChange={(e) => dispatch({ type: 'setShowWind', value: e.target.checked })}
                />
                Flechas de viento
              </label>
            </div>
          )}
        </Popover>
      </header>

      <div className={styles.canvasWrap}>
        {grid ? (
          <Terrain3D
            grid={grid}
            field={field}
            variable={shown}
            gfsField={gfsField}
            view={effectiveView}
            exaggeration={exaggeration}
            wind={wind}
            places={places}
            selectedPoint={point}
            onPick={onPick}
          >
            {!forecast && !loading && <p className={styles.pill}>Elige fecha y pulsa Predecir</p>}
            {loading && (
              <p className={styles.pill} role="status">
                <span className={styles.spinner} aria-hidden="true" /> Calculando mapas de 3 km…
              </p>
            )}
            {frostView && frost.loading && !loading && (
              <p className={styles.pill} role="status">
                <span className={styles.spinner} aria-hidden="true" /> Probabilidad de helada…
              </p>
            )}
            {frostView && frost.error && (
              <p className={`${styles.pill} ${styles.pillWarn}`} role="alert" title={frost.error}>
                Prob. helada no disponible
              </p>
            )}
          </Terrain3D>
        ) : (
          <div className={styles.placeholder} role="status">
            <span className={styles.spinner} aria-hidden="true" /> Cargando relieve…
          </div>
        )}
      </div>

      {forecast && times.length > 0 && (
        <>
          <HourScrubber times={times} index={hour} onChange={onHour} frostMask={frostMask} />
          <div className={styles.kpis} aria-label="Resumen de la hora seleccionada">
            <Kpi
              label="T mínima"
              testId="kpi-tmin"
              value={formatSigned(kpi.minIa)}
              unit="°C"
              sub={`GFS ${formatSigned(kpi.minGfs)} °C`}
              tone={kpi.minIa !== null && kpi.minIa < 0 ? 'frost' : undefined}
              title="Temperatura más baja del dominio en esta hora: IA 3 km frente a GFS 27 km"
            />
            <Kpi
              label="Área bajo 0 °C"
              testId="kpi-frost"
              value={formatNumber(kpi.frostIa, 0)}
              unit="%"
              sub={`GFS ${formatNumber(kpi.frostGfs, 0)} %`}
              tone={kpi.frostIa ? 'frost' : undefined}
              title="Parte del dominio con helada (T < 0 °C) en esta hora"
            />
            <Kpi
              label="Detalle"
              testId="kpi-detail"
              value={pixels.toLocaleString('es-PE')}
              unit="px"
              sub={`GFS ${kpi.cells ?? '—'} celdas`}
              title="Valores distintos sobre la misma zona: píxeles de 3 km de la IA frente a celdas de 27 km del GFS"
            />
            <Kpi
              label="Velocidad"
              testId="kpi-speed"
              value={formatNumber(latencyS, 1)}
              unit="s"
              sub={`${maps} ${maps === 1 ? 'mapa' : 'mapas'} · WRF: horas`}
              tone="accent"
              title="Tiempo del modelo para todos los mapas de 3 km de este pronóstico"
            />
          </div>
        </>
      )}
    </section>
  );
}
