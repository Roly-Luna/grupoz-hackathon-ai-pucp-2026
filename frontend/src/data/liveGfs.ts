/**
 * The current GFS forecast (Open-Meteo, cached by the model API: GET /v1/gfs/latest) and its merge with the archived
 * GFS of the test period (public/data/gfs_test.bin), so the calendar, the "¿Y si…?" sliders and the 27 km view work
 * the same for both: one GfsCube whose validDays hold the live days and the archive days.
 */

import { API_BASE } from '../api/index.ts';
import { createGfsCube } from './gfs.ts';
import { GFS_COLS, GFS_ROWS, GFS_VARIABLES, type DayWindow, type GfsCube, type GfsMeta } from './types.ts';

const FRAME = GFS_ROWS * GFS_COLS * GFS_VARIABLES.length;
const HOUR_MS = 3600_000;
/** The first download of the server can take a while; past this the app falls back to the archive only. */
const LIVE_TIMEOUT_MS = 45_000;

/** Body of GET /v1/gfs/latest (backend/app_model/service/schemas.py, LiveGfsResponse). */
export interface LiveGfsResponse {
  source: string;
  fetched_at: string;
  stale: boolean;
  warning: string | null;
  start_time: string;
  end_time: string;
  hours: number;
  shape: [number, number, number, number];
  variables: string[];
  layout: string;
  days: string[];
  default_day: string | null;
  data: string;
}

/** What the UI shows about the live source. */
export interface LiveGfsInfo {
  source: string;
  /** ISO UTC time of the download. */
  fetchedAt: string;
  stale: boolean;
  warning: string | null;
  /** UTC days (YYYY-MM-DD) with the full 49-hour window. */
  days: string[];
  /** The night that starts this evening in Lima, as chosen by the server. */
  defaultDay: string | null;
}

/** A cube part: its metadata and raw float32 values. */
export interface GfsPart {
  meta: GfsMeta;
  values: Float32Array;
}

const iso = (ms: number): string => new Date(ms).toISOString().replace('.000Z', 'Z');

function decodeBase64(text: string): ArrayBuffer {
  const binary = atob(text);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
  return bytes.buffer;
}

/** Turn the API body into a cube part (with a GfsMeta like the archive's) and the live info. */
export function liveGfsPart(body: LiveGfsResponse, template: GfsMeta | null): { part: GfsPart; info: LiveGfsInfo } {
  const [hours, rows, cols, vars] = body.shape;
  if (rows !== GFS_ROWS || cols !== GFS_COLS || vars !== GFS_VARIABLES.length) {
    throw new Error(`GFS en vivo con forma inesperada: ${body.shape.join('x')}`);
  }
  const start = Date.parse(body.start_time);
  const times = Array.from({ length: hours }, (_, i) => iso(start + i * HOUR_MS));
  const windows: Record<string, DayWindow> = {};
  for (const day of body.days) {
    const first = Date.parse(`${day}T00:00:00Z`) - 12 * HOUR_MS;
    const startIndex = Math.round((first - start) / HOUR_MS);
    if (startIndex < 0 || startIndex + 49 > hours) continue;
    windows[day] = { startIndex, startTime: iso(first), endTime: iso(first + 48 * HOUR_MS), frames: 49 };
  }
  const meta: GfsMeta = {
    ...(template ?? {
      dtype: 'float32',
      byteOrder: 'little-endian',
      variables: [...GFS_VARIABLES],
      units: { rh: '%', t: 'K', u: 'm/s', v: 'm/s' },
      rowOrder: 'north_to_south',
      colOrder: 'west_to_east',
      rowOrderNote: 'GFS row 0 = north (lat -7.25), column 0 = west (lon -79.0).',
      timesNote: 'Hourly valid times (UTC).',
      targetHoursUtc: [0, 3, 6, 9, 12, 15, 18, 21],
      windowRule: {
        description: 'Recommended POST window for day D: 49 hourly frames from 12 UTC of D-1 to 12 UTC of D+1.',
        hoursBeforeDay: 12,
        hoursAfterDay: 36,
        frames: 49,
      },
      localTime: { zone: 'America/Lima', utcOffsetHours: -5 },
    }),
    source: body.source,
    file: 'GET /v1/gfs/latest',
    layout: body.layout,
    shape: [hours, rows, cols, vars],
    times,
    validDays: Object.keys(windows).sort(),
    windows,
  } as GfsMeta;
  const values = new Float32Array(decodeBase64(body.data));
  if (values.length !== hours * FRAME) throw new Error('GFS en vivo incompleto');
  const info: LiveGfsInfo = {
    source: body.source,
    fetchedAt: body.fetched_at,
    stale: body.stale,
    warning: body.warning,
    days: meta.validDays,
    defaultDay: body.default_day && windows[body.default_day] ? body.default_day : meta.validDays[0] ?? null,
  };
  return { part: { meta, values }, info };
}

/** Download the current GFS from the model API. */
export async function fetchLiveGfs(template: GfsMeta | null): Promise<{ part: GfsPart; info: LiveGfsInfo }> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), LIVE_TIMEOUT_MS);
  try {
    const res = await fetch(`${API_BASE}/v1/gfs/latest`, { signal: controller.signal });
    if (!res.ok) {
      let detail = `HTTP ${res.status}`;
      try {
        const body = (await res.json()) as { detail?: { message?: string } | string };
        detail = typeof body.detail === 'string' ? body.detail : body.detail?.message ?? detail;
      } catch {
        // Not JSON: keep the status.
      }
      throw new Error(detail);
    }
    return liveGfsPart((await res.json()) as LiveGfsResponse, template);
  } catch (e) {
    if (e instanceof DOMException && e.name === 'AbortError') throw new Error('Open-Meteo tardó demasiado');
    throw e;
  } finally {
    clearTimeout(timer);
  }
}

/** One cube with the frames of every part, in order; window indices are shifted to the merged cube. */
export function mergeGfsParts(parts: GfsPart[]): GfsCube {
  if (parts.length === 0) throw new Error('Sin datos GFS');
  const total = parts.reduce((n, p) => n + p.meta.times.length, 0);
  const values = new Float32Array(total * FRAME);
  const times: string[] = [];
  const windows: Record<string, DayWindow> = {};
  let offset = 0;
  for (const part of parts) {
    values.set(part.values, offset * FRAME);
    times.push(...part.meta.times);
    for (const [day, w] of Object.entries(part.meta.windows)) windows[day] = { ...w, startIndex: w.startIndex + offset };
    offset += part.meta.times.length;
  }
  const meta: GfsMeta = {
    ...parts[0].meta,
    source: parts.map((p) => p.meta.source).join(' + '),
    shape: [total, GFS_ROWS, GFS_COLS, GFS_VARIABLES.length],
    times,
    validDays: Object.keys(windows).sort(),
    windows,
  };
  return createGfsCube(meta, values.buffer);
}
