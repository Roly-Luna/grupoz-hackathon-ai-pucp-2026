/**
 * Pure helpers that turn API responses and the GFS cube into flat Float32Array fields for the terrain, legends and
 * charts. Every field is 70 x 35 values, index row * 35 + col, row 0 = south, col 0 = west (the API's WRF layout).
 * Units: T in degC, RH in %, wind = speed in m/s.
 */

import type { ForecastResponse } from '../api/index.ts';
import { WRF_COLS, WRF_ROWS, gfsBlocksFor, type GfsCube, type Grid } from '../data/index.ts';
import type { FieldVariable } from './store.ts';

const KELVIN = 273.15;
const SIZE = WRF_ROWS * WRF_COLS;

const fieldCache = new WeakMap<ForecastResponse, Map<string, Float32Array>>();

function cacheFor(forecast: ForecastResponse): Map<string, Float32Array> {
  let map = fieldCache.get(forecast);
  if (!map) {
    map = new Map();
    fieldCache.set(forecast, map);
  }
  return map;
}

function flatten(matrix: number[][], transform?: (x: number) => number): Float32Array {
  const out = new Float32Array(SIZE);
  for (let r = 0; r < WRF_ROWS; r++) {
    const line = matrix[r];
    for (let c = 0; c < WRF_COLS; c++) {
      const value = line?.[c] ?? Number.NaN;
      out[r * WRF_COLS + c] = transform ? transform(value) : value;
    }
  }
  return out;
}

/** Whether the forecast carries the full 70 x 35 grid (not only cells). */
export function hasFullGrid(forecast: ForecastResponse | null): forecast is ForecastResponse {
  return !!forecast && forecast.forecasts.length > 0 && forecast.forecasts.every((f) => !!f.grid);
}

/**
 * The model output for one variable and hour as 2450 values (row 0 = south). T in degC, RH in %, wind speed in m/s.
 * Returns null when the hour is missing or the forecast was created with cells only. Results are memoised.
 */
export function getField(forecast: ForecastResponse | null, variable: FieldVariable, hourIdx: number)
  : Float32Array | null {
  const grid = forecast?.forecasts[hourIdx]?.grid;
  if (!forecast || !grid) return null;
  const key = `${variable}:${hourIdx}`;
  const cache = cacheFor(forecast);
  const hit = cache.get(key);
  if (hit) return hit;
  let out: Float32Array;
  if (variable === 't') {
    out = flatten(grid.t, (k) => k - KELVIN);
  } else if (variable === 'rh') {
    out = flatten(grid.rh);
  } else {
    const { u, v } = getWind(forecast, hourIdx) ?? { u: new Float32Array(SIZE), v: new Float32Array(SIZE) };
    out = new Float32Array(SIZE);
    for (let i = 0; i < SIZE; i++) out[i] = Math.hypot(u[i], v[i]);
  }
  cache.set(key, out);
  return out;
}

/** U and V (m/s) of one hour, 2450 values each (row 0 = south), or null. Memoised. */
export function getWind(forecast: ForecastResponse | null, hourIdx: number): { u: Float32Array; v: Float32Array } | null {
  const grid = forecast?.forecasts[hourIdx]?.grid;
  if (!forecast || !grid) return null;
  const cache = cacheFor(forecast);
  let u = cache.get(`u:${hourIdx}`);
  let v = cache.get(`v:${hourIdx}`);
  if (!u || !v) {
    u = flatten(grid.u);
    v = flatten(grid.v);
    cache.set(`u:${hourIdx}`, u);
    cache.set(`v:${hourIdx}`, v);
  }
  return { u, v };
}

/** Valid time (ISO UTC) of an hour of the forecast, or null. */
export function getValidTime(forecast: ForecastResponse | null, hourIdx: number): string | null {
  return forecast?.forecasts[hourIdx]?.valid_time ?? null;
}

/** Value of a 2450 field at a WRF pixel. */
export function valueAt(field: Float32Array | null, row: number, col: number): number | null {
  if (!field) return null;
  const value = field[row * WRF_COLS + col];
  return Number.isFinite(value) ? value : null;
}

/** Min and max of a field, ignoring NaN. */
export function fieldRange(field: Float32Array | null): [number, number] | null {
  if (!field) return null;
  let lo = Infinity;
  let hi = -Infinity;
  for (const x of field) {
    if (Number.isFinite(x)) {
      if (x < lo) lo = x;
      if (x > hi) hi = x;
    }
  }
  return lo <= hi ? [lo, hi] : null;
}

// ------------------------------------------------------------------------------------------------ GFS 27 km

const gfsCache = new WeakMap<GfsCube, Map<string, Float32Array | null>>();

/**
 * The GFS input frame valid at `validTime`, shown on the WRF grid as 27 km blocks (each WRF pixel takes its nearest
 * GFS cell), in the same units as getField: T in degC, RH in %, wind speed in m/s. The scenario sliders are NOT
 * applied (pass `adjust` to apply the same transform as the POST). Null when the time is not in the cube.
 */
export function getGfsField(
  cube: GfsCube | null,
  grid: Grid | null,
  validTime: string | null,
  variable: FieldVariable,
  adjust?: { dT: number; rhMul: number; windMul: number; nightDT: number; night: boolean },
): Float32Array | null {
  if (!cube || !grid || !validTime) return null;
  const idx = cube.indexOf(validTime);
  if (idx < 0) return null;
  const adjustKey = adjust ? `${adjust.dT}|${adjust.rhMul}|${adjust.windMul}|${adjust.night ? adjust.nightDT : 0}` : '-';
  const key = `${variable}:${idx}:${adjustKey}`;
  let cache = gfsCache.get(cube);
  if (!cache) {
    cache = new Map();
    gfsCache.set(cube, cache);
  }
  if (cache.has(key)) return cache.get(key) ?? null;

  const frame = cube.frame(idx);
  let out: Float32Array;
  if (variable === 't') {
    const shift = adjust ? adjust.dT + (adjust.night ? adjust.nightDT : 0) : 0;
    out = gfsBlocksFor(grid, frame, 't').map((k) => Math.min(340, Math.max(180, k + shift)) - KELVIN);
  } else if (variable === 'rh') {
    const mul = adjust?.rhMul ?? 1;
    out = gfsBlocksFor(grid, frame, 'rh').map((x) => Math.min(100, Math.max(0, x * mul)));
  } else {
    const mul = adjust?.windMul ?? 1;
    const u = gfsBlocksFor(grid, frame, 'u');
    const v = gfsBlocksFor(grid, frame, 'v');
    out = new Float32Array(SIZE);
    for (let i = 0; i < SIZE; i++) out[i] = Math.hypot(u[i], v[i]) * mul;
  }
  cache.set(key, out);
  return out;
}

/** GFS U and V (m/s) on the WRF grid as 27 km blocks, for the wind arrows of the GFS view. */
export function getGfsWind(cube: GfsCube | null, grid: Grid | null, validTime: string | null, windMul = 1)
  : { u: Float32Array; v: Float32Array } | null {
  if (!cube || !grid || !validTime) return null;
  const idx = cube.indexOf(validTime);
  if (idx < 0) return null;
  const frame = cube.frame(idx);
  const u = gfsBlocksFor(grid, frame, 'u');
  const v = gfsBlocksFor(grid, frame, 'v');
  if (windMul !== 1) {
    for (let i = 0; i < SIZE; i++) {
      u[i] *= windMul;
      v[i] *= windMul;
    }
  }
  return { u, v };
}

// ------------------------------------------------------------------------------------------------ time labels

/** "00Z" style label of an ISO UTC time. */
export function utcHourLabel(iso: string): string {
  return `${String(new Date(iso).getUTCHours()).padStart(2, '0')}Z`;
}

/** "19:00" local time in Lima (UTC-5, no DST). */
export function limaTimeLabel(iso: string): string {
  const d = new Date(Date.parse(iso) - 5 * 3600_000);
  return `${String(d.getUTCHours()).padStart(2, '0')}:00`;
}

/** "mié 10 jul" style label of a Lima calendar date for an ISO UTC time. */
export function limaDateLabel(iso: string): string {
  const d = new Date(Date.parse(iso) - 5 * 3600_000);
  return d.toLocaleDateString('es-PE', { weekday: 'short', day: 'numeric', month: 'short', timeZone: 'UTC' });
}

/** "10 jul 2024" label of a YYYY-MM-DD day. */
export function dayLabel(day: string, long = false): string {
  const d = new Date(`${day}T12:00:00Z`);
  return d.toLocaleDateString('es-PE', long
    ? { weekday: 'long', day: 'numeric', month: 'long', year: 'numeric', timeZone: 'UTC' }
    : { day: 'numeric', month: 'short', year: 'numeric', timeZone: 'UTC' });
}
