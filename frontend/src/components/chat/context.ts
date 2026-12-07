/**
 * Builds the short context block that the chat prepends to the user's message when a forecast is on screen, so the
 * agent answers with the numbers the user sees (its own model tool cannot read a stored forecast).
 *
 * Input: the shared store state plus the static grid and places (for the pixel and the place name). Output: Spanish
 * plain text, under about 1200 chars, starting with CONTEXT_HEADER; null when there is no forecast with a full grid.
 */

import { WRF_COLS, WRF_ROWS, latLonToPixel, type Grid, type Place } from '../../data/index.ts';
import { getField, hasFullGrid, limaDateLabel, limaTimeLabel, utcHourLabel } from '../../state/selectors.ts';
import { isAdjusted, type AppState } from '../../state/store.ts';

export const CONTEXT_HEADER = '[Contexto del pronóstico en pantalla]';
export const CONTEXT_FOOTER = '[Fin del contexto]';
export const CONTEXT_MAX_CHARS = 1200;

/** Area of one WRF pixel (3 km x 3 km), km². */
const PIXEL_KM2 = 9;
const PIXELS = WRF_ROWS * WRF_COLS;

export interface ContextInput {
  state: Pick<AppState, 'forecast' | 'selectedHourIndex' | 'selectedPoint' | 'forecastAdjust' | 'forecastModified'>;
  grid: Grid | null;
  places: readonly Place[];
}

export interface ResolvedPoint {
  name: string;
  row: number;
  col: number;
  elevationM: number | null;
}

function fmt(value: number, digits = 1): string {
  if (!Number.isFinite(value)) return 's/d';
  const text = value.toFixed(digits);
  return Number(text) === 0 ? (0).toFixed(digits) : text;
}

/** Same default as the left panel: Huaraz, else the first place. */
function defaultPlace(places: readonly Place[]): Place | undefined {
  return places.find((p) => p.name.toLowerCase().startsWith('huaraz')) ?? places[0];
}

/** The point the context describes: the clicked pixel (named when it is a known place) or the default place. */
export function resolveContextPoint({ state, grid, places }: Pick<ContextInput, 'grid' | 'places'> & { state: Pick<AppState, 'selectedPoint'> })
  : ResolvedPoint | null {
  const picked = state.selectedPoint;
  if (!picked) {
    const place = defaultPlace(places);
    return place ? { name: place.name, row: place.row, col: place.col, elevationM: place.elevationM } : null;
  }
  const pixel = grid ? latLonToPixel(grid, picked.lat, picked.lon) : null;
  if (!pixel) return null;
  const place = places.find((p) => p.row === pixel.row && p.col === pixel.col);
  const name = place?.name ?? `punto elegido (${picked.lat.toFixed(3)}, ${picked.lon.toFixed(3)})`;
  return { name, row: pixel.row, col: pixel.col, elevationM: pixel.elevationM };
}

function adjustText(state: ContextInput['state']): string | null {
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

/** The context block, or null when no forecast with a full grid is loaded. */
export function buildForecastContext(input: ContextInput): string | null {
  const { state } = input;
  const forecast = state.forecast;
  if (!hasFullGrid(forecast)) return null;

  const frames = forecast.forecasts;
  const hour = Math.max(0, Math.min(frames.length - 1, state.selectedHourIndex));
  const times = frames.map((f) => f.valid_time);
  const selectedTime = times[hour];
  const point = resolveContextPoint(input);

  const lines: string[] = [CONTEXT_HEADER];
  const mode = forecast.mode === 'fast' ? 'rápido' : 'completo';
  const local = (iso: string) => `${limaDateLabel(iso)} ${limaTimeLabel(iso)}`;
  lines.push(`Pronóstico ${forecast.forecast_id}: IA 3 km (malla 70x35) desde GFS 27 km, modo ${mode}.`);
  if (times.length) lines.push(`Ventana (hora de Lima, UTC-5): ${local(times[0])} → ${local(times[times.length - 1])}.`);
  if (selectedTime) lines.push(`Hora elegida en el mapa: ${local(selectedTime)} (${utcHourLabel(selectedTime)}).`);

  if (point) {
    const elev = point.elevationM != null ? `, ${Math.round(point.elevationM)} m` : '';
    lines.push(`Punto: ${point.name}${elev}.`);
    const t: number[] = [];
    const rh: number[] = [];
    const wind: number[] = [];
    for (let h = 0; h < frames.length; h++) {
      const i = point.row * WRF_COLS + point.col;
      t.push(getField(forecast, 't', h)?.[i] ?? Number.NaN);
      rh.push(getField(forecast, 'rh', h)?.[i] ?? Number.NaN);
      wind.push(getField(forecast, 'wind', h)?.[i] ?? Number.NaN);
    }
    lines.push(`Horas Lima: ${times.map(limaTimeLabel).join(', ')}`);
    lines.push(`T °C: ${t.map((x) => fmt(x)).join(', ')}`);
    lines.push(`HR %: ${rh.map((x) => fmt(x, 0)).join(', ')}`);
    lines.push(`Viento m/s: ${wind.map((x) => fmt(x)).join(', ')}`);
    const frost = times.filter((_, h) => t[h] < 0).map(limaTimeLabel);
    lines.push(`Helada en el punto (T<0 °C): ${frost.length ? frost.join(', ') : 'ninguna hora'}.`);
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
  lines.push('Responde con estos valores; no hace falta llamar herramientas para este pronóstico.');
  lines.push(CONTEXT_FOOTER);

  let text = lines.join('\n');
  if (text.length > CONTEXT_MAX_CHARS) {
    // Keep header and footer; drop the longest middle lines first (the series) until it fits.
    const middle = lines.slice(1, -1);
    while (`${CONTEXT_HEADER}\n${middle.join('\n')}\n${CONTEXT_FOOTER}`.length > CONTEXT_MAX_CHARS && middle.length > 1) {
      let longest = 0;
      for (let i = 1; i < middle.length; i++) if (middle[i].length > middle[longest].length) longest = i;
      middle.splice(longest, 1);
    }
    text = `${CONTEXT_HEADER}\n${middle.join('\n')}\n${CONTEXT_FOOTER}`;
  }
  return text;
}

/** The message actually sent to the agent: the context block (if any), a blank line and the user's text. */
export function withContext(userText: string, context: string | null): string {
  return context ? `${context}\n\nPregunta del usuario: ${userText}` : userText;
}
