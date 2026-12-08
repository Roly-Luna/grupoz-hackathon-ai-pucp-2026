/**
 * Frost probability map (0..100 %) of one forecast hour from GET /v1/forecasts/{id}/frost.
 *
 * Only runs when the live OpenAPI declares the endpoint (features.frost). The endpoint is newer than this client, so
 * the query is built from features.frostParams (a time-like parameter gets the hour's valid_time, other required
 * parameters their declared default) and the response is searched for a 70 x 35 matrix that belongs to the hour.
 * Probabilities given as 0..1 are scaled to %.
 *
 * The current API returns per-hour summaries plus its calibration (sigma_k, threshold_c), not the matrix. Then the
 * map is computed here with the API's own formula, p = Phi((threshold_c - T_c) / sigma_k), on the forecast's T of
 * that hour: the same numbers as frost.png and the per-pixel answers of the endpoint.
 */

import { useEffect, useState } from 'react';
import { api, describeError, type ApiFeatures, type FrostParams, type ForecastResponse } from '../../api/index.ts';
import { WRF_COLS, WRF_ROWS } from '../../data/index.ts';

const SIZE = WRF_ROWS * WRF_COLS;
const TIME_PARAM = /^(valid_time|time|hour|valid_at|datetime)$/i;
const TIME_KEY = /^(valid_time|time|valid_at|datetime)$/i;
const MATRIX_KEY = /prob|frost|grid|value|map/i;

type Json = unknown;

function isRecord(v: Json): v is Record<string, Json> {
  return typeof v === 'object' && v !== null && !Array.isArray(v);
}

/** A 70 x 35 numeric matrix (row 0 = south, like the forecast grids) flattened, or null. */
function asMatrix(v: Json): Float32Array | null {
  if (!Array.isArray(v) || v.length !== WRF_ROWS) return null;
  const out = new Float32Array(SIZE);
  for (let r = 0; r < WRF_ROWS; r++) {
    const row: Json = v[r];
    if (!Array.isArray(row) || row.length !== WRF_COLS) return null;
    for (let c = 0; c < WRF_COLS; c++) {
      const x: Json = row[c];
      out[r * WRF_COLS + c] = typeof x === 'number' ? x : Number.NaN;
    }
  }
  return out;
}

/** First 70 x 35 matrix in an object, preferring probability-like keys, searching one level of nesting. */
function findMatrix(obj: Record<string, Json>, depth = 0): Float32Array | null {
  const keys = Object.keys(obj).sort((a, b) => Number(MATRIX_KEY.test(b)) - Number(MATRIX_KEY.test(a)));
  for (const k of keys) {
    const m = asMatrix(obj[k]);
    if (m) return m;
  }
  if (depth > 0) return null;
  for (const k of keys) {
    const v = obj[k];
    if (isRecord(v)) {
      const m = findMatrix(v, depth + 1);
      if (m) return m;
    }
  }
  return null;
}

function sameTime(a: Json, b: string): boolean {
  return typeof a === 'string' && Date.parse(a) === Date.parse(b);
}

/** The matrix of the hour: from a per-hour list entry with a matching time, else from the top level. */
export function extractFrostField(body: Json, validTime: string): Float32Array | null {
  if (!isRecord(body)) return null;
  let field: Float32Array | null = null;
  for (const v of Object.values(body)) {
    if (!Array.isArray(v)) continue;
    const entry = v.find((e: Json) => isRecord(e) && Object.entries(e).some(([k, x]) => TIME_KEY.test(k) && sameTime(x, validTime)));
    if (isRecord(entry)) {
      field = findMatrix(entry);
      if (field) break;
    }
  }
  field ??= findMatrix(body);
  if (!field) return null;
  let max = -Infinity;
  for (const x of field) if (Number.isFinite(x) && x > max) max = x;
  if (max <= 1) for (let i = 0; i < SIZE; i++) field[i] = field[i]! * 100;
  return field;
}

/** Standard normal CDF (Abramowitz-Stegun 7.1.26 erf, |error| < 1.5e-7). */
function phi(z: number): number {
  const x = Math.abs(z) / Math.SQRT2;
  const t = 1 / (1 + 0.3275911 * x);
  const y = 1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x);
  return z >= 0 ? 0.5 * (1 + y) : 0.5 * (1 - y);
}

/** Per-pixel probability (%) from the hour's temperature (degC) and the calibration the API returned. */
export function frostFromTemperature(body: Json, tField: Float32Array | null): Float32Array | null {
  if (!tField || tField.length !== SIZE || !isRecord(body)) return null;
  const cal = isRecord(body.calibration) ? body.calibration : {};
  const sigma = typeof cal.sigma_k === 'number' && cal.sigma_k > 0 ? cal.sigma_k : null;
  const threshold = typeof body.threshold_c === 'number' ? body.threshold_c : 0;
  if (sigma === null) return null;
  const out = new Float32Array(SIZE);
  for (let i = 0; i < SIZE; i++) {
    const t = tField[i]!;
    out[i] = Number.isFinite(t) ? 100 * phi((threshold - t) / sigma) : Number.NaN;
  }
  return out;
}

function buildParams(features: ApiFeatures, validTime: string): FrostParams {
  const params: FrostParams = {};
  for (const p of features.frostParams ?? []) {
    if (TIME_PARAM.test(p.name)) params[p.name] = validTime;
    else if (p.required && p.default !== undefined && p.default !== null) params[p.name] = p.default as FrostParams[string];
  }
  return params;
}

export interface FrostProbability {
  field: Float32Array | null;
  loading: boolean;
  error: string | null;
}

const cache = new Map<string, Float32Array>();

export function useFrostProbability(
  forecast: ForecastResponse | null,
  validTime: string | null,
  features: ApiFeatures | null,
  enabled: boolean,
  tField: Float32Array | null = null,
): FrostProbability {
  const [state, setState] = useState<FrostProbability>({ field: null, loading: false, error: null });
  const id = forecast?.forecast_id ?? null;

  useEffect(() => {
    if (!enabled || !features?.frost || !id || !validTime) {
      setState({ field: null, loading: false, error: null });
      return;
    }
    const key = `${id}|${validTime}`;
    const hit = cache.get(key);
    if (hit) {
      setState({ field: hit, loading: false, error: null });
      return;
    }
    const ctrl = new AbortController();
    setState((s) => ({ field: s.field, loading: true, error: null }));
    api
      .frost(id, buildParams(features, validTime), { signal: ctrl.signal })
      .then((body) => {
        const field = extractFrostField(body, validTime) ?? frostFromTemperature(body, tField);
        if (!field) throw new Error('Respuesta sin mapa de probabilidad');
        cache.set(key, field);
        setState({ field, loading: false, error: null });
      })
      .catch((e: unknown) => {
        if (ctrl.signal.aborted) return;
        setState({ field: null, loading: false, error: describeError(e) });
      });
    return () => ctrl.abort();
    // tField changes with (forecast, hour), already covered by id and validTime.
  }, [enabled, features, id, validTime]);

  return state;
}
