/**
 * Small colour bar legend (title with unit, bar, a few ticks) for the terrain overlay.
 * For temperature a marker shows 0 °C, the frost threshold.
 */

import { COLORMAPS, cssGradient, legendPosition, legendTicks } from '../../styles/colormaps.ts';
import {
  ELEVATION_DOMAIN,
  ELEVATION_TICKS,
  FROST_DOMAIN,
  FROST_TICKS,
  elevationCssGradient,
  frostCssGradient,
  type TerrainColorKey,
} from './terrainColors.ts';
import styles from './Legend.module.css';

export interface LegendProps {
  variable: TerrainColorKey;
  className?: string;
}

const TITLES: Readonly<Record<TerrainColorKey, string>> = {
  t: 'Temperatura · °C',
  rh: 'Humedad · %',
  wind: 'Viento · m/s',
  frostp: 'Prob. de helada · %',
  elevation: 'Elevación · m',
};

function linearScale(
  domain: readonly [number, number],
  ticks: readonly number[],
  gradient: string,
  format: (v: number) => string,
) {
  const [lo, hi] = domain;
  const position = (v: number) => Math.min(1, Math.max(0, (v - lo) / (hi - lo)));
  return { gradient, ticks: ticks.map((value) => ({ value, position: position(value), label: format(value) })) };
}

function scale(variable: TerrainColorKey) {
  if (variable === 'elevation') {
    return linearScale(ELEVATION_DOMAIN, ELEVATION_TICKS, elevationCssGradient(), (v) => (v === 0 ? '0' : `${v / 1000}k`));
  }
  if (variable === 'frostp') {
    return linearScale(FROST_DOMAIN, FROST_TICKS, frostCssGradient(), (v) => String(v));
  }
  // The unit is in the title, so the ticks carry numbers only.
  const ticks = legendTicks(variable).map((t) => ({ ...t, label: t.label.replace(/\s*(°C|%|m\/s)$/, '') }));
  return { gradient: cssGradient(variable), ticks };
}

export default function Legend({ variable, className }: LegendProps) {
  const title = TITLES[variable];
  const { gradient, ticks } = scale(variable);
  const zeroAt = variable === 't' ? legendPosition('t', COLORMAPS.t.center ?? 0) : null;
  const rootClass = [styles.legend, className ?? ''].filter(Boolean).join(' ');

  return (
    <figure className={rootClass} aria-label={`Leyenda: ${title}${zeroAt !== null ? ', azul = bajo 0 °C' : ''}`}>
      <figcaption className={styles.title}>{title}</figcaption>
      <div className={styles.barWrap}>
        <div className={styles.bar} style={{ background: gradient }} aria-hidden="true" />
        {zeroAt !== null && <span className={styles.zero} style={{ left: `${zeroAt * 100}%` }} aria-hidden="true" />}
      </div>
      <div className={styles.ticks} aria-hidden="true">
        {ticks.map((t) => (
          <span
            key={t.value}
            className={styles.tick}
            style={{ left: `${t.position * 100}%`, transform: `translateX(-${t.position * 100}%)` }}
          >
            {t.label}
          </span>
        ))}
      </div>
    </figure>
  );
}
