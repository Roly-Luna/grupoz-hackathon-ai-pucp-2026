/**
 * Shared colour maps for the 3D terrain, map legends and charts.
 * The stops mirror the --cmap-* variables in tokens.css; change both together.
 *
 * Keys match the API map names (`/v1/forecasts/{id}/maps/{rh|t|wind}.png`).
 * Values are in display units: T in degC (the API returns T in K for the raw cube; convert with kelvinToCelsius),
 * RH in %, wind speed in m/s.
 */

export type ColormapKey = 't' | 'rh' | 'wind';

/** RGB triplet, each channel 0..255. */
export type Rgb = readonly [number, number, number];

export interface ColorStop {
  /** Value in display units at which this colour applies. */
  readonly value: number;
  readonly color: string;
}

export interface Colormap {
  readonly key: ColormapKey;
  /** Spanish label for legends. */
  readonly label: string;
  readonly unit: string;
  /** Values outside [min, max] are clamped to the end colours. */
  readonly domain: readonly [number, number];
  readonly stops: readonly ColorStop[];
  /** Values to label on a legend. */
  readonly ticks: readonly number[];
  readonly kind: 'diverging' | 'sequential';
  /** Centre of a diverging map (0 degC for temperature). */
  readonly center?: number;
}

export const TEMPERATURE: Colormap = {
  key: 't',
  label: 'Temperatura',
  unit: '°C',
  domain: [-20, 34],
  kind: 'diverging',
  center: 0,
  stops: [
    { value: -20, color: '#313695' },
    { value: -12, color: '#4575b4' },
    { value: -6, color: '#74add1' },
    { value: -2, color: '#abd9e9' },
    { value: 0, color: '#f4f6f8' },
    { value: 4, color: '#fee090' },
    { value: 10, color: '#fdae61' },
    { value: 18, color: '#f46d43' },
    { value: 26, color: '#d73027' },
    { value: 34, color: '#a50026' },
  ],
  ticks: [-20, -10, 0, 10, 20, 30],
};

export const RELATIVE_HUMIDITY: Colormap = {
  key: 'rh',
  label: 'Humedad relativa',
  unit: '%',
  domain: [0, 100],
  kind: 'sequential',
  stops: [
    { value: 0, color: '#10262e' },
    { value: 20, color: '#154850' },
    { value: 40, color: '#1a6d70' },
    { value: 60, color: '#23938c' },
    { value: 80, color: '#4cbfa8' },
    { value: 100, color: '#b8f1df' },
  ],
  ticks: [0, 25, 50, 75, 100],
};

export const WIND_SPEED: Colormap = {
  key: 'wind',
  label: 'Velocidad del viento',
  unit: 'm/s',
  domain: [0, 20],
  kind: 'sequential',
  stops: [
    { value: 0, color: '#1b1736' },
    { value: 3, color: '#36296a' },
    { value: 6, color: '#5d3a98' },
    { value: 10, color: '#9445ad' },
    { value: 14, color: '#c957b4' },
    { value: 20, color: '#f6a6dc' },
  ],
  ticks: [0, 5, 10, 15, 20],
};

export const COLORMAPS: Readonly<Record<ColormapKey, Colormap>> = {
  t: TEMPERATURE,
  rh: RELATIVE_HUMIDITY,
  wind: WIND_SPEED,
};

export const KELVIN_OFFSET = 273.15;

export function kelvinToCelsius(k: number): number {
  return k - KELVIN_OFFSET;
}

export function windSpeed(u: number, v: number): number {
  return Math.hypot(u, v);
}

function hexToRgb(hex: string): Rgb {
  const h = hex.replace('#', '');
  const n = Number.parseInt(h.length === 3 ? h.replace(/(.)/g, '$1$1') : h, 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

// Parsed once per map: value-sorted stops with RGB channels.
const parsedStops = new Map<ColormapKey, ReadonlyArray<{ value: number; rgb: Rgb }>>();

function stopsOf(cmap: Colormap): ReadonlyArray<{ value: number; rgb: Rgb }> {
  let s = parsedStops.get(cmap.key);
  if (!s) {
    s = [...cmap.stops].sort((a, b) => a.value - b.value).map((st) => ({ value: st.value, rgb: hexToRgb(st.color) }));
    parsedStops.set(cmap.key, s);
  }
  return s;
}

function resolve(cmap: Colormap | ColormapKey): Colormap {
  return typeof cmap === 'string' ? COLORMAPS[cmap] : cmap;
}

/** Linear interpolation between stops in RGB; clamps outside the domain. NaN maps to a neutral grey. */
export function valueToRgb(cmap: Colormap | ColormapKey, value: number): Rgb {
  const stops = stopsOf(resolve(cmap));
  if (!Number.isFinite(value)) return [96, 104, 120];
  const first = stops[0]!;
  const last = stops[stops.length - 1]!;
  if (value <= first.value) return first.rgb;
  if (value >= last.value) return last.rgb;
  for (let i = 1; i < stops.length; i++) {
    const hi = stops[i]!;
    if (value <= hi.value) {
      const lo = stops[i - 1]!;
      const t = (value - lo.value) / (hi.value - lo.value);
      return [
        Math.round(lo.rgb[0] + (hi.rgb[0] - lo.rgb[0]) * t),
        Math.round(lo.rgb[1] + (hi.rgb[1] - lo.rgb[1]) * t),
        Math.round(lo.rgb[2] + (hi.rgb[2] - lo.rgb[2]) * t),
      ];
    }
  }
  return last.rgb;
}

/** Same as valueToRgb with channels in 0..1 (for three.js vertex colours, linear workflow aside). */
export function valueToRgbFloat(cmap: Colormap | ColormapKey, value: number): [number, number, number] {
  const [r, g, b] = valueToRgb(cmap, value);
  return [r / 255, g / 255, b / 255];
}

export function valueToCss(cmap: Colormap | ColormapKey, value: number): string {
  const [r, g, b] = valueToRgb(cmap, value);
  return `rgb(${r} ${g} ${b})`;
}

/**
 * Fills `out` (length >= values.length * 3) with 0..1 RGB for each value. Handy for BufferGeometry colour attributes.
 * Returns `out`.
 */
export function fillColors(
  cmap: Colormap | ColormapKey,
  values: ArrayLike<number>,
  out: Float32Array = new Float32Array(values.length * 3),
): Float32Array {
  const c = resolve(cmap);
  for (let i = 0; i < values.length; i++) {
    const [r, g, b] = valueToRgb(c, values[i]!);
    out[i * 3] = r / 255;
    out[i * 3 + 1] = g / 255;
    out[i * 3 + 2] = b / 255;
  }
  return out;
}

/** Position of a value along the legend, 0..1 (clamped). */
export function legendPosition(cmap: Colormap | ColormapKey, value: number): number {
  const [min, max] = resolve(cmap).domain;
  return Math.min(1, Math.max(0, (value - min) / (max - min)));
}

/** CSS linear-gradient for a horizontal (90deg) or vertical (0deg, bottom to top) legend bar. */
export function cssGradient(cmap: Colormap | ColormapKey, angleDeg = 90): string {
  const c = resolve(cmap);
  const parts = c.stops.map((s) => `${s.color} ${(legendPosition(c, s.value) * 100).toFixed(3)}%`);
  return `linear-gradient(${angleDeg}deg, ${parts.join(', ')})`;
}

/** Ticks with their 0..1 legend position and a formatted label (with unit on the last tick). */
export function legendTicks(cmap: Colormap | ColormapKey): Array<{ value: number; position: number; label: string }> {
  const c = resolve(cmap);
  return c.ticks.map((value, i) => ({
    value,
    position: legendPosition(c, value),
    label: i === c.ticks.length - 1 ? `${value} ${c.unit}` : String(value),
  }));
}

/** SVG <linearGradient> stops (offset 0..1) for charts. */
export function svgGradientStops(cmap: Colormap | ColormapKey): Array<{ offset: number; color: string }> {
  const c = resolve(cmap);
  return c.stops.map((s) => ({ offset: legendPosition(c, s.value), color: s.color }));
}
