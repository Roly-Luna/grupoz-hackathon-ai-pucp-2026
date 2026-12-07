/**
 * Forecast actions shared by the Predict button and the history list: create (POST), open (GET) and delete (DELETE).
 */

import { useCallback } from 'react';
import { ApiError, api, type ForecastRequest, type ForecastResponse } from '../api/index.ts';
import { buildRequestFromCube, defaultTargetTimes, type GfsCube, type Place } from '../data/index.ts';
import { isAdjusted, useStore, type AppState, type ForecastErrorInfo, type HistoryEntry } from './store.ts';
import { useAssets } from './assets.tsx';

/** One request at a time: a new one (or Cancel) aborts the previous. */
let inflight: AbortController | null = null;

export function toErrorInfo(error: unknown): ForecastErrorInfo {
  if (error instanceof ApiError) {
    let message = error.message;
    if (error.kind === 'network') message = 'No se pudo conectar con la API del modelo';
    else if (error.isUnavailable) message = `Servicio no disponible por ahora (HTTP ${error.status}). ${error.message}`;
    else if (error.isNotFound) message = 'El pronóstico ya no existe en el servidor (404).';
    return { message, errors: error.errors, status: error.status };
  }
  return { message: error instanceof Error ? error.message : String(error), errors: [], status: 0 };
}

/** Day D of a forecast: the UTC date of its first predicted hour. */
export function forecastDay(forecast: ForecastResponse): string {
  return (forecast.forecasts[0]?.valid_time ?? forecast.input.start_time).slice(0, 10);
}

/**
 * The POST body for the current inputs: the uploaded JSON when there is one, otherwise the bundled GFS window of
 * day D with the "¿Y si…?" sliders applied. target_times is omitted when all 9 default hours are selected.
 */
export function buildBody(state: AppState, cube: GfsCube | null): ForecastRequest {
  const fast = state.features?.fastMode && state.mode === 'fast';
  const reference = state.clientReference.trim();
  if (state.customRequest) {
    const body: ForecastRequest = { ...state.customRequest.body };
    if (fast) body.mode = 'fast';
    if (reference) body.client_reference = reference.slice(0, 128);
    return body;
  }
  if (!cube) throw new Error('Los datos GFS aún se están cargando');
  if (!state.day) throw new Error('Elige un día');
  if (state.targets.length === 0) throw new Error('Elige al menos una hora');
  const all = defaultTargetTimes(state.day);
  const allSelected = all.every((t) => state.targets.includes(t));
  // Keep the chronological order of the chips.
  const targets = allSelected ? undefined : all.filter((t) => state.targets.includes(t));
  const body = buildRequestFromCube(cube, state.day, {
    dT: state.adjust.dT,
    rhMul: state.adjust.rhMul,
    windMul: state.adjust.windMul,
    nightDT: state.adjust.nightDT,
    ...(targets ? { targets } : {}),
    ...(fast ? { mode: 'fast' as const } : {}),
    ...(reference ? { clientReference: reference } : {}),
  });
  return body as ForecastRequest;
}

function defaultPoint(places: Place[]): { lat: number; lon: number } | null {
  const place = places.find((p) => p.name === 'Huaraz') ?? places[0];
  return place ? { lat: place.lat, lon: place.lon } : null;
}

export function useForecastActions() {
  const { state, dispatch } = useStore();
  const { cube, places } = useAssets();

  const predict = useCallback(async () => {
    let body: ForecastRequest;
    try {
      body = buildBody(state, cube);
    } catch (e) {
      dispatch({ type: 'forecastError', error: toErrorInfo(e) });
      return;
    }
    inflight?.abort();
    const controller = new AbortController();
    inflight = controller;
    dispatch({ type: 'forecastStart' });
    const started = performance.now();
    try {
      const forecast = await api.createForecast(body, { signal: controller.signal });
      const modified = !state.customRequest && isAdjusted(state.adjust);
      dispatch({
        type: 'forecastSuccess',
        forecast,
        roundTripMs: performance.now() - started,
        modified,
        adjust: state.customRequest ? null : { ...state.adjust },
      });
      const entry: HistoryEntry = {
        id: forecast.forecast_id,
        label: state.customRequest ? state.customRequest.fileName : forecastDay(forecast),
        createdAt: forecast.created_at,
        mode: forecast.mode ?? 'full',
        modified,
      };
      dispatch({ type: 'addHistory', entry });
      if (!state.selectedPoint) dispatch({ type: 'selectPoint', point: defaultPoint(places) });
    } catch (e) {
      if (e instanceof ApiError && e.kind === 'aborted') {
        dispatch({ type: 'forecastCancel' });
      } else {
        dispatch({ type: 'forecastError', error: toErrorInfo(e) });
      }
    } finally {
      if (inflight === controller) inflight = null;
    }
  }, [state, cube, places, dispatch]);

  const cancel = useCallback(() => {
    inflight?.abort();
  }, []);

  const open = useCallback(async (entry: HistoryEntry) => {
    inflight?.abort();
    const controller = new AbortController();
    inflight = controller;
    dispatch({ type: 'forecastStart' });
    try {
      const forecast = await api.getForecast(entry.id, undefined, { signal: controller.signal, timeoutMs: 90_000 });
      dispatch({
        type: 'forecastSuccess',
        forecast,
        roundTripMs: null,
        modified: !!entry.modified,
        adjust: null,
      });
      if (!state.selectedPoint) dispatch({ type: 'selectPoint', point: defaultPoint(places) });
    } catch (e) {
      if (e instanceof ApiError && e.kind === 'aborted') {
        dispatch({ type: 'forecastCancel' });
        return;
      }
      if (e instanceof ApiError && e.isNotFound) dispatch({ type: 'removeHistory', id: entry.id });
      dispatch({ type: 'forecastError', error: toErrorInfo(e) });
    } finally {
      if (inflight === controller) inflight = null;
    }
  }, [dispatch, places, state.selectedPoint]);

  /** DELETE on the server, then drop it from the history (also when it was already gone: 404). */
  const remove = useCallback(async (id: string): Promise<string | null> => {
    try {
      await api.deleteForecast(id);
    } catch (e) {
      if (!(e instanceof ApiError && e.isNotFound)) return toErrorInfo(e).message;
    }
    dispatch({ type: 'removeHistory', id });
    if (state.forecast?.forecast_id === id) dispatch({ type: 'clearForecast' });
    return null;
  }, [dispatch, state.forecast]);

  return { predict, cancel, open, remove };
}
