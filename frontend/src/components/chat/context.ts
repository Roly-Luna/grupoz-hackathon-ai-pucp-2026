/**
 * Builds the structured "context" object that goes with each chat message when a forecast is on screen: the forecast
 * id, day D, the selected hour and point, an optional activity, and a compact Spanish summary of what the user sees.
 * The agent receives it as a separate block (never as the user's text) and uses its tools for anything beyond it.
 *
 * Input: the shared store state plus the static grid and places. Output: a ChatContext, or null when no forecast with
 * a full grid is loaded.
 */

import type { ChatContext } from '../../api/agent.ts';
import { SUMMARY_MAX_CHARS } from '../../api/agent.ts';
import { WRF_COLS, WRF_ROWS, latLonToPixel, type Grid, type Place } from '../../data/index.ts';
import { getField, hasFullGrid, limaDateLabel, limaTimeLabel, utcHourLabel } from '../../state/selectors.ts';
import { isAdjusted, type AppState } from '../../state/store.ts';
import type { ForecastResponse } from '../../api/index.ts';

/** Area of one WRF pixel (3 km x 3 km), km². */
const PIXEL_KM2 = 9;
const PIXELS = WRF_ROWS * WRF_COLS;

type ContextState = Pick<AppState, 'forecast' | 'selectedHourIndex' | 'selectedPoint' | 'forecastAdjust' | 'forecastModified'>;

export interface ContextInput {
  state: ContextState;
  grid: Grid | null;
  places: readonly Place[];
  /** The user's question: named places it mentions get their own short series line in the summary. */
  question?: string;
  /** Activity id for a recommendation request. */
  activity?: string | null;
}

export interface ResolvedPoint {
  /** Place name, or "punto elegido (lat, lon)" for an unnamed clicked pixel. */
  name: string;
  /** Whether it is a named place (not just a clicked pixel). */
  named: boolean;
  lat: number;
  lon: number;
  row: number;
  col: number;
  elevationM: number | null;
}

function fmt(value: number, digits = 1): string {
  if (!Number.isFinite(value)) return 's/d';
  const text = value.toFixed(digits);
  return Number(text) === 0 ? (0).toFixed(digits) : text;
}

const normalize = (text: string) => text.normalize('NFD').replace(/[̀-ͯ]/g, '').toLowerCase();

/** "Huaraz" from "Huaraz, ciudad". */
export const shortName = (name: string) => name.split(',')[0].trim();

/** Known places named in the question (by their short name, accents ignored), at most `max`. */
function mentionedPlaces(question: string | undefined, places: readonly Place[], max = 2): Place[] {
  if (!question) return [];
  const q = normalize(question);
  return places.filter((p) => q.includes(normalize(shortName(p.name)))).slice(0, max);
}

/** Same default as the left panel: Huaraz, else the first place. */
function defaultPlace(places: readonly Place[]): Place | undefined {
  return places.find((p) => p.name.toLowerCase().startsWith('huaraz')) ?? places[0];
}

/** The point the context describes: the clicked pixel (named when it is a known place) or the default place. */
export function resolveContextPoint({ state, grid, places }: { state: Pick<AppState, 'selectedPoint'>; grid: Grid | null; places: readonly Place[] })
  : ResolvedPoint | null {
  const picked = state.selectedPoint;
  if (!picked) {
    const place = defaultPlace(places);
    return place
      ? { name: place.name, named: true, lat: place.lat, lon: place.lon, row: place.row, col: place.col, elevationM: place.elevationM }
      : null;
  }
  const pixel = grid ? latLonToPixel(grid, picked.lat, picked.lon) : null;
  if (!pixel) return null;
  const place = places.find((p) => p.row === pixel.row && p.col === pixel.col);
  return {
    name: place?.name ?? `punto elegido (${picked.lat.toFixed(3)}, ${picked.lon.toFixed(3)})`,
    named: !!place,
    lat: picked.lat,
    lon: picked.lon,
    row: pixel.row,
    col: pixel.col,
    elevationM: pixel.elevationM,
  };
}

/** Day D (YYYY-MM-DD) of a forecast: the UTC date most of its target hours fall on (D 00Z ... D+1 00Z). */
export function forecastDay(forecast: ForecastResponse | null): string | null {
  if (!forecast?.forecasts.length) return null;
  const counts = new Map<string, number>();
  for (const f of forecast.forecasts) {
    const day = new Date(f.valid_time).toISOString().slice(0, 10);
    counts.set(day, (counts.get(day) ?? 0) + 1);
  }
  return [...counts.entries()].sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]))[0][0];
}

function adjustText(state: ContextState): string | null {
  const a = state.forecastAdjust;
  if (!a) return state.forecastModified ? 'Escenario "¿Y si…?" modificado.' : null;
  if (!isAdjusted(a)) return null;
  const parts: string[] = [];
  if (a.dT) parts.push(`ΔT ${a.dT > 0 ? '+' : ''}${fmt(a.dT)} °C`);
  if (a.nightDT) parts.push(`ΔT noche ${a.nightDT > 0 ? '+' : ''}${fmt(a.nightDT)} °C`);
  if (a.windMul !== 1) parts.push(`viento ×${fmt(a.windMul)}`);
  if (a.rhMul !== 1) parts.push(`HR ×${fmt(a.rhMul)}`);
  return `Escenario "¿Y si…?" aplicado al GFS: ${parts.join(', ')}.`;
}

/** Compact Spanish summary of the forecast on screen (at most SUMMARY_MAX_CHARS), or null without a full grid. */
export function buildSummary(input: ContextInput): string | null {
  const { state } = input;
  const forecast = state.forecast;
  if (!hasFullGrid(forecast)) return null;

  const frames = forecast.forecasts;
  const hour = Math.max(0, Math.min(frames.length - 1, state.selectedHourIndex));
  const times = frames.map((f) => f.valid_time);
  const selectedTime = times[hour];
  const point = resolveContextPoint(input);

  const series = (row: number, col: number) => {
    const i = row * WRF_COLS + col;
    const t: number[] = [];
    const rh: number[] = [];
    const wind: number[] = [];
    for (let h = 0; h < frames.length; h++) {
      t.push(getField(forecast, 't', h)?.[i] ?? Number.NaN);
      rh.push(getField(forecast, 'rh', h)?.[i] ?? Number.NaN);
      wind.push(getField(forecast, 'wind', h)?.[i] ?? Number.NaN);
    }
    const frost = times.filter((_, h) => t[h] < 0).map(limaTimeLabel);
    return { t, rh, wind, frost };
  };

  const lines: string[] = [];
  const mode = forecast.mode === 'fast' ? 'rápido' : 'completo';
  const local = (iso: string) => `${limaDateLabel(iso)} ${limaTimeLabel(iso)}`;
  lines.push(`IA 3 km (malla 70x35) desde GFS 27 km, modo ${mode}.`);
  if (times.length) lines.push(`Ventana (hora de Lima, UTC-5): ${local(times[0])} → ${local(times[times.length - 1])}.`);
  if (selectedTime) lines.push(`Hora elegida en el mapa: ${local(selectedTime)} (${utcHourLabel(selectedTime)}).`);

  if (point) {
    const elev = point.elevationM != null ? `, ${Math.round(point.elevationM)} m` : '';
    lines.push(`Punto: ${point.name}${elev}.`);
    const { t, rh, wind, frost } = series(point.row, point.col);
    lines.push(`Horas Lima: ${times.map(limaTimeLabel).join(', ')}`);
    lines.push(`T °C: ${t.map((x) => fmt(x)).join(', ')}`);
    lines.push(`HR %: ${rh.map((x) => fmt(x, 0)).join(', ')}`);
    lines.push(`Viento m/s: ${wind.map((x) => fmt(x)).join(', ')}`);
    lines.push(`Helada en el punto (T<0 °C): ${frost.length ? frost.join(', ') : 'ninguna hora'}.`);
  }

  // Places named in the question that are not the selected point (e.g. "¿Habrá helada en Huaraz?" with Caraz selected).
  for (const place of mentionedPlaces(input.question, input.places)) {
    if (point && place.row === point.row && place.col === point.col) continue;
    const { t, frost } = series(place.row, place.col);
    lines.push(
      `Lugar mencionado: ${place.name}, ${Math.round(place.elevationM)} m. T °C: ${t.map((x) => fmt(x)).join(', ')}; `
      + `helada: ${frost.length ? frost.join(', ') : 'ninguna hora'}.`,
    );
  }

  const tField = getField(forecast, 't', hour);
  if (tField) {
    let below = 0;
    let tMin = Infinity;
    for (const x of tField) {
      if (x < 0) below++;
      if (x < tMin) tMin = x;
    }
    const pct = Math.round((below / PIXELS) * 100);
    lines.push(`A esa hora en toda la malla: área bajo 0 °C ${below * PIXEL_KM2} km² (${pct} %), Tmín ${fmt(tMin)} °C.`);
  }

  const adjust = adjustText(state);
  if (adjust) lines.push(adjust);

  // Drop the longest lines (the series) until it fits; the first lines (window, hour, point) are kept.
  while (lines.join('\n').length > SUMMARY_MAX_CHARS && lines.length > 3) {
    let longest = 3;
    for (let i = 4; i < lines.length; i++) if (lines[i].length > lines[longest].length) longest = i;
    lines.splice(longest, 1);
  }
  return lines.join('\n').slice(0, SUMMARY_MAX_CHARS);
}

/** The context object sent with a message, or null when no forecast with a full grid is on screen. */
export function buildChatContext(input: ContextInput): ChatContext | null {
  const forecast = input.state.forecast;
  if (!hasFullGrid(forecast)) return null;
  const frames = forecast.forecasts;
  const hour = Math.max(0, Math.min(frames.length - 1, input.state.selectedHourIndex));
  const point = resolveContextPoint(input);
  return {
    forecast_id: forecast.forecast_id,
    day: forecastDay(forecast),
    valid_time: frames[hour]?.valid_time ?? null,
    place: point ? (point.named ? point.name : null) : null,
    lat: point ? Number(point.lat.toFixed(4)) : null,
    lon: point ? Number(point.lon.toFixed(4)) : null,
    activity: input.activity ?? null,
    summary: buildSummary(input),
  };
}
