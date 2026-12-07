/**
 * The GFS test-period cube (public/data/gfs_test.bin + gfs_test.meta.json) and the POST /v1/forecasts body built
 * from it.
 *
 * Layout: float32 little-endian, C order (frame, row, col, variable), variables rh %, t K, u m/s, v m/s;
 * GFS row 0 = north, column 0 = west, exactly as frames[i].rh[row][col] in the request.
 */

import { cached, fetchBinary, fetchJson } from './assets.ts';
import {
  GFS_COLS,
  GFS_ROWS,
  GFS_VARIABLES,
  type ForecastModeName,
  type ForecastRequestBody,
  type GfsCube,
  type GfsField,
  type GfsFrame,
  type GfsMeta,
  type GfsVariable,
} from './types.ts';

const VARS = GFS_VARIABLES.length;

/** Request value limits of the API (INPUT_RANGES in app_modelo/service/schemas.py); RH is physically capped at 100. */
const LIMITS: Record<GfsVariable, [number, number]> = {
  rh: [0, 100],
  t: [180, 340],
  u: [-75, 75],
  v: [-75, 75],
};

/** Night in Lima (UTC-5): local 18:00 to 05:59. */
const NIGHT_START_LOCAL = 18;
const NIGHT_END_LOCAL = 6;

function isLittleEndianHost(): boolean {
  return new Uint8Array(new Uint16Array([1]).buffer)[0] === 1;
}

/** Wrap the raw bytes of gfs_test.bin in a GfsCube (pure; used by the loader and by tests). */
export function createGfsCube(meta: GfsMeta, buffer: ArrayBuffer): GfsCube {
  const [frames, rows, cols, vars] = meta.shape;
  if (rows !== GFS_ROWS || cols !== GFS_COLS || vars !== VARS || meta.times.length !== frames) {
    throw new Error(`Cubo GFS con forma inesperada: ${meta.shape.join('x')}`);
  }
  const count = frames * rows * cols * vars;
  if (buffer.byteLength !== count * 4) {
    throw new Error(`gfs_test.bin mide ${buffer.byteLength} bytes; se esperaban ${count * 4}`);
  }
  let cube: Float32Array;
  if (isLittleEndianHost()) {
    cube = new Float32Array(buffer);
  } else {
    const view = new DataView(buffer);
    cube = new Float32Array(count);
    for (let i = 0; i < count; i++) cube[i] = view.getFloat32(i * 4, true);
  }
  const timeIndex = new Map(meta.times.map((t, i) => [t, i]));
  const varIndex = (variable: GfsVariable | number): number =>
    typeof variable === 'number' ? variable : GFS_VARIABLES.indexOf(variable);

  const get = (frameIdx: number, variable: GfsVariable | number, row: number, col: number): number =>
    cube[((frameIdx * GFS_ROWS + row) * GFS_COLS + col) * VARS + varIndex(variable)];

  const field = (frameIdx: number, k: number): GfsField => {
    const out: GfsField = [];
    for (let r = 0; r < GFS_ROWS; r++) {
      const line: number[] = new Array(GFS_COLS);
      for (let c = 0; c < GFS_COLS; c++) line[c] = cube[((frameIdx * GFS_ROWS + r) * GFS_COLS + c) * VARS + k];
      out.push(line);
    }
    return out;
  };

  return {
    meta,
    times: meta.times,
    cube,
    get,
    frame: (frameIdx) => ({ rh: field(frameIdx, 0), t: field(frameIdx, 1), u: field(frameIdx, 2), v: field(frameIdx, 3) }),
    indexOf: (time) => timeIndex.get(normaliseIso(time)) ?? -1,
  };
}

/** Load (once) the GFS test-period cube. */
export const loadGfsCube = cached(async (): Promise<GfsCube> => {
  const meta = await fetchJson<GfsMeta>('gfs_test.meta.json');
  return createGfsCube(meta, await fetchBinary(meta.file));
});

/** "2024-07-10T00:00:00.000Z" or "2024-07-10T00:00:00+00:00" → "2024-07-10T00:00:00Z". */
function normaliseIso(time: string): string {
  const ms = Date.parse(time);
  return Number.isNaN(ms) ? time : new Date(ms).toISOString().replace('.000Z', 'Z');
}

/** Whether a UTC valid time falls in the Lima night (local 18:00 to 05:59). */
export function isNightUtc(time: string, utcOffsetHours = -5): boolean {
  const local = (new Date(time).getUTCHours() + utcOffsetHours + 24) % 24;
  return local >= NIGHT_START_LOCAL || local < NIGHT_END_LOCAL;
}

/** The 9 hours the API forecasts by default for day D: 00..21 UTC every 3 h, plus 00 UTC of D+1. */
export function defaultTargetTimes(day: string): string[] {
  const start = Date.parse(`${day}T00:00:00Z`);
  return Array.from({ length: 9 }, (_, i) => new Date(start + i * 3 * 3600_000).toISOString().replace('.000Z', 'Z'));
}

export interface RequestOptions {
  /** K added to T in every frame (default 0). */
  dT?: number;
  /** Factor applied to RH, then capped to 0..100 % (default 1). */
  rhMul?: number;
  /** Factor applied to U and V (default 1). */
  windMul?: number;
  /** Extra K added to T in the Lima night hours, local 18:00-05:59 (default 0). */
  nightDT?: number;
  /** ISO UTC target_times (00..21 UTC every 3 h, inside the window); omitted = the API's default 9 hours. */
  targets?: string[];
  /** WRF pixels to return ({row 0 = south, col}); omitted = the full 70 x 35 grid. */
  cells?: { row: number; col: number }[];
  /** Only send it when GET /v1/model lists modes: the API rejects unknown fields. */
  mode?: ForecastModeName;
  clientReference?: string;
}

const round2 = (x: number): number => Math.round(x * 100) / 100;
const clamp = (x: number, [lo, hi]: [number, number]): number => Math.min(hi, Math.max(lo, x));

/**
 * Build the exact POST /v1/forecasts body for day D from an already loaded cube: the recommended 49-frame window
 * (12 UTC of D-1 to 12 UTC of D+1), with the scenario sliders applied and every value rounded to 2 decimals.
 */
export function buildRequestFromCube(cube: GfsCube, day: string, opts: RequestOptions = {}): ForecastRequestBody {
  const window = cube.meta.windows[day];
  if (!window) {
    throw new Error(`El día ${day} no tiene la ventana completa de 49 horas en los datos GFS de prueba`);
  }
  const { dT = 0, rhMul = 1, windMul = 1, nightDT = 0 } = opts;
  const offset = cube.meta.localTime?.utcOffsetHours ?? -5;
  const frames: GfsFrame[] = [];
  for (let i = 0; i < window.frames; i++) {
    const f = window.startIndex + i;
    const tShift = dT + (nightDT !== 0 && isNightUtc(cube.times[f], offset) ? nightDT : 0);
    const make = (k: number, transform: (x: number) => number, limits: [number, number]): GfsField => {
      const out: GfsField = [];
      for (let r = 0; r < GFS_ROWS; r++) {
        const line: number[] = new Array(GFS_COLS);
        for (let c = 0; c < GFS_COLS; c++) {
          line[c] = round2(clamp(transform(cube.cube[((f * GFS_ROWS + r) * GFS_COLS + c) * VARS + k]), limits));
        }
        out.push(line);
      }
      return out;
    };
    frames.push({
      rh: make(0, (x) => x * rhMul, LIMITS.rh),
      t: make(1, (x) => x + tShift, LIMITS.t),
      u: make(2, (x) => x * windMul, LIMITS.u),
      v: make(3, (x) => x * windMul, LIMITS.v),
    });
  }
  const body: ForecastRequestBody = { gfs: { start_time: window.startTime, frames } };
  if (opts.targets && opts.targets.length > 0) body.target_times = opts.targets.map(normaliseIso);
  if (opts.cells && opts.cells.length > 0) body.cells = opts.cells;
  if (opts.clientReference) body.client_reference = opts.clientReference.slice(0, 128);
  if (opts.mode) body.mode = opts.mode;
  return body;
}

/** Same as buildRequestFromCube, loading the cube first (cached). */
export async function buildRequestForDay(day: string, opts: RequestOptions = {}): Promise<ForecastRequestBody> {
  return buildRequestFromCube(await loadGfsCube(), day, opts);
}
