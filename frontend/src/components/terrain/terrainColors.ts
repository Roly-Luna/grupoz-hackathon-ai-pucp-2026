/**
 * Colour helpers for the 3D terrain: the shared data colour maps (src/styles/colormaps.ts) converted to linear RGB
 * for three.js vertex colours, plus a dark hypsometric map for the empty state (terrain coloured by elevation).
 */

import { valueToRgb, type ColormapKey } from '../../styles/colormaps.ts';

/** Data variable the terrain can be coloured by: a model field, or the frost probability (0..100 %). */
export type TerrainVariable = ColormapKey | 'frostp';

/** Colour key of the terrain: a data variable, or the elevation (empty state). */
export type TerrainColorKey = TerrainVariable | 'elevation';

/** Frost probability stops in % (sequential ice blue: dark = unlikely, bright = likely). */
export const FROST_STOPS: ReadonlyArray<{ value: number; color: string }> = [
  { value: 0, color: '#6b5a48' }, // tierra de la puna: sin riesgo
  { value: 15, color: '#5d5f86' }, // lavanda del anochecer: riesgo bajo
  { value: 40, color: '#3577b8' },
  { value: 65, color: '#5ea6d4' },
  { value: 85, color: '#9fd8ff' },
  { value: 100, color: '#eef9ff' },
];

export const FROST_DOMAIN: readonly [number, number] = [0, 100];
export const FROST_TICKS: readonly number[] = [0, 25, 50, 75, 100];

/** Elevation stops in metres (night-friendly hypsometric tints: valley greens, puna browns, glacier white). */
export const ELEVATION_STOPS: ReadonlyArray<{ value: number; color: string }> = [
  { value: 0, color: '#173a3a' },
  { value: 1000, color: '#24563f' },
  { value: 2000, color: '#4f7448' },
  { value: 3000, color: '#857f55' },
  { value: 3800, color: '#9b8467' },
  { value: 4500, color: '#b3aba0' },
  { value: 5100, color: '#dfe7ee' },
  { value: 5800, color: '#ffffff' },
];

export const ELEVATION_DOMAIN: readonly [number, number] = [0, 5800];
export const ELEVATION_TICKS: readonly number[] = [0, 1000, 2000, 3000, 4000, 5000];

type RgbStop = { value: number; rgb: readonly [number, number, number] };

function toRgbStops(stops: ReadonlyArray<{ value: number; color: string }>): RgbStop[] {
  return stops.map((s) => {
    const n = Number.parseInt(s.color.slice(1), 16);
    return { value: s.value, rgb: [(n >> 16) & 255, (n >> 8) & 255, n & 255] as const };
  });
}

function interpolate(stops: RgbStop[], v: number): readonly [number, number, number] {
  if (!Number.isFinite(v)) return [96, 104, 120];
  const first = stops[0]!;
  const last = stops[stops.length - 1]!;
  if (v <= first.value) return first.rgb;
  if (v >= last.value) return last.rgb;
  for (let i = 1; i < stops.length; i++) {
    const hi = stops[i]!;
    if (v <= hi.value) {
      const lo = stops[i - 1]!;
      const t = (v - lo.value) / (hi.value - lo.value);
      return [
        lo.rgb[0] + (hi.rgb[0] - lo.rgb[0]) * t,
        lo.rgb[1] + (hi.rgb[1] - lo.rgb[1]) * t,
        lo.rgb[2] + (hi.rgb[2] - lo.rgb[2]) * t,
      ];
    }
  }
  return last.rgb;
}

const elevationRgb = toRgbStops(ELEVATION_STOPS);
const frostRgb = toRgbStops(FROST_STOPS);

export function elevationToRgb(m: number): readonly [number, number, number] {
  return interpolate(elevationRgb, m);
}

export function frostToRgb(pct: number): readonly [number, number, number] {
  return interpolate(frostRgb, pct);
}

function stopsGradient(
  stops: ReadonlyArray<{ value: number; color: string }>,
  [min, max]: readonly [number, number],
  angleDeg: number,
): string {
  const parts = stops.map((s) => `${s.color} ${(((s.value - min) / (max - min)) * 100).toFixed(2)}%`);
  return `linear-gradient(${angleDeg}deg, ${parts.join(', ')})`;
}

/** CSS gradient of the elevation map (for its legend). */
export function elevationCssGradient(angleDeg = 90): string {
  return stopsGradient(ELEVATION_STOPS, ELEVATION_DOMAIN, angleDeg);
}

/** CSS gradient of the frost probability map (for its legend). */
export function frostCssGradient(angleDeg = 90): string {
  return stopsGradient(FROST_STOPS, FROST_DOMAIN, angleDeg);
}

// sRGB 0..255 -> linear 0..1 lookup (three.js treats vertex colours as linear and outputs sRGB).
const SRGB_TO_LINEAR = new Float32Array(256);
for (let i = 0; i < 256; i++) {
  const c = i / 255;
  SRGB_TO_LINEAR[i] = c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
}

function linear(channel: number): number {
  const i = Math.max(0, Math.min(255, Math.round(channel)));
  return SRGB_TO_LINEAR[i]!;
}

/** Linear RGB (0..1) of a value under a terrain colour key, written into out[o..o+2]. */
export function writeLinearColor(key: TerrainColorKey, value: number, out: Float32Array, o: number): void {
  const rgb = key === 'elevation' ? elevationToRgb(value) : key === 'frostp' ? frostToRgb(value) : valueToRgb(key, value);
  out[o] = linear(rgb[0]);
  out[o + 1] = linear(rgb[1]);
  out[o + 2] = linear(rgb[2]);
}

/** Display string of a value with its unit, Spanish locale. */
export function formatValue(key: TerrainColorKey, value: number): string {
  if (!Number.isFinite(value)) return 'sin dato';
  switch (key) {
    case 't':
      return `${value.toLocaleString('es-PE', { minimumFractionDigits: 1, maximumFractionDigits: 1 })} °C`;
    case 'rh':
      return `${Math.round(value).toLocaleString('es-PE')} %`;
    case 'wind':
      return `${value.toLocaleString('es-PE', { minimumFractionDigits: 1, maximumFractionDigits: 1 })} m/s`;
    case 'elevation':
      return `${Math.round(value).toLocaleString('es-PE')} m`;
    case 'frostp':
      return `${Math.round(value).toLocaleString('es-PE')} %`;
  }
}

/** Short Spanish name of a terrain colour key, for tooltips. */
export const VARIABLE_SHORT: Readonly<Record<TerrainColorKey, string>> = {
  t: 'Temperatura',
  rh: 'Humedad',
  wind: 'Viento',
  frostp: 'Prob. helada',
  elevation: 'Elevación',
};
