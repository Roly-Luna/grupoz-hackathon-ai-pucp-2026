/**
 * Shared application state: a React context + reducer. Owned by the shell; panels and terrain only import it.
 *
 * Usage:
 *   const { state, dispatch } = useStore();
 *   dispatch({ type: 'selectPoint', point: { lat, lon } });
 */

import { createContext, createElement, useContext, useMemo, useReducer, type Dispatch, type ReactNode } from 'react';
import type { ApiFeatures, ForecastMode, ForecastRequest, ForecastResponse, HealthResponse } from '../api/index.ts';

/** Variable shown on the terrain, legends and charts. Wind = speed from u and v. */
export type FieldVariable = 't' | 'rh' | 'wind';

/** Terrain view: model output (IA 3 km), raw input (GFS 27 km) or a swipe between them. */
export type ViewMode = 'ia' | 'gfs' | 'split';

export interface LatLon {
  lat: number;
  lon: number;
}

/** "¿Y si…?" sliders applied to the real GFS before sending. Neutral values leave it untouched. */
export interface Adjust {
  /** degC (= K) added to T in every frame. */
  dT: number;
  /** Factor applied to RH (then clipped 0..100). */
  rhMul: number;
  /** Factor applied to U and V. */
  windMul: number;
  /** Extra degC added to T only in the night hours. */
  nightDT: number;
}

export const NEUTRAL_ADJUST: Adjust = { dT: 0, rhMul: 1, windMul: 1, nightDT: 0 };

export function isAdjusted(adjust: Adjust): boolean {
  return adjust.dT !== 0 || adjust.rhMul !== 1 || adjust.windMul !== 1 || adjust.nightDT !== 0;
}

/** A request uploaded as JSON (advanced), replacing the bundled GFS scenario. */
export interface CustomRequest {
  fileName: string;
  body: ForecastRequest;
}

/** Error of the last forecast request, flattened for display. */
export interface ForecastErrorInfo {
  message: string;
  errors: string[];
  status: number;
}

export interface HistoryEntry {
  id: string;
  /** Day D (YYYY-MM-DD) or the custom file name. */
  label: string;
  createdAt: string;
  mode?: ForecastMode | undefined;
  modified?: boolean | undefined;
}

export type ForecastStatus = 'idle' | 'loading' | 'success' | 'error';

export interface AppState {
  // ----- inputs
  /** Day D to forecast (YYYY-MM-DD), null until the GFS metadata is loaded. */
  day: string | null;
  /** Selected target times (ISO UTC). All 9 selected = omit target_times in the POST. */
  targets: string[];
  adjust: Adjust;
  mode: ForecastMode;
  clientReference: string;
  customRequest: CustomRequest | null;

  // ----- forecast
  forecast: ForecastResponse | null;
  forecastStatus: ForecastStatus;
  forecastError: ForecastErrorInfo | null;
  /** Date.now() when the current request started (for the elapsed-seconds counter). */
  requestStartedAt: number | null;
  /** Wall-clock duration of the last successful request in ms (network + model). */
  lastRoundTripMs: number | null;
  /** Whether the forecast in view was created with a modified scenario. */
  forecastModified: boolean;
  /** The sliders the forecast in view was created with (null = unknown, e.g. reopened from history). */
  forecastAdjust: Adjust | null;

  // ----- view
  selectedHourIndex: number;
  variable: FieldVariable;
  view: ViewMode;
  /** Vertical exaggeration of the terrain. */
  exaggeration: number;
  showWind: boolean;
  selectedPoint: LatLon | null;

  // ----- environment
  features: ApiFeatures | null;
  health: HealthResponse | null;
  healthError: string | null;
  history: HistoryEntry[];
}

export type Action =
  | { type: 'setDay'; day: string; targets: string[] }
  | { type: 'setTargets'; targets: string[] }
  | { type: 'setAdjust'; adjust: Partial<Adjust> }
  | { type: 'resetAdjust' }
  | { type: 'setMode'; mode: ForecastMode }
  | { type: 'setClientReference'; value: string }
  | { type: 'setCustomRequest'; custom: CustomRequest | null }
  | { type: 'forecastStart' }
  | {
    type: 'forecastSuccess';
    forecast: ForecastResponse;
    roundTripMs: number | null;
    modified: boolean;
    adjust: Adjust | null;
  }
  | { type: 'forecastError'; error: ForecastErrorInfo }
  | { type: 'forecastCancel' }
  | { type: 'clearForecast' }
  | { type: 'selectHour'; index: number }
  | { type: 'setVariable'; variable: FieldVariable }
  | { type: 'setView'; view: ViewMode }
  | { type: 'setExaggeration'; value: number }
  | { type: 'setShowWind'; value: boolean }
  | { type: 'selectPoint'; point: LatLon | null }
  | { type: 'setFeatures'; features: ApiFeatures }
  | { type: 'setHealth'; health: HealthResponse | null; error: string | null }
  | { type: 'addHistory'; entry: HistoryEntry }
  | { type: 'removeHistory'; id: string };

export const HISTORY_KEY = 'andes3km.history.v1';
export const HISTORY_MAX = 8;

function loadHistory(): HistoryEntry[] {
  try {
    const raw = globalThis.localStorage?.getItem(HISTORY_KEY);
    const parsed: unknown = raw ? JSON.parse(raw) : [];
    if (!Array.isArray(parsed)) return [];
    return parsed
      .filter((e): e is HistoryEntry =>
        typeof e === 'object' && e !== null && typeof (e as HistoryEntry).id === 'string'
        && typeof (e as HistoryEntry).label === 'string' && typeof (e as HistoryEntry).createdAt === 'string')
      .slice(0, HISTORY_MAX);
  } catch {
    return [];
  }
}

function saveHistory(history: HistoryEntry[]): void {
  try {
    globalThis.localStorage?.setItem(HISTORY_KEY, JSON.stringify(history));
  } catch {
    // Storage full or disabled: history is a convenience only.
  }
}

export function initialState(): AppState {
  return {
    day: null,
    targets: [],
    adjust: { ...NEUTRAL_ADJUST },
    mode: 'full',
    clientReference: '',
    customRequest: null,
    forecast: null,
    forecastStatus: 'idle',
    forecastError: null,
    requestStartedAt: null,
    lastRoundTripMs: null,
    forecastModified: false,
    forecastAdjust: null,
    selectedHourIndex: 0,
    variable: 't',
    view: 'ia',
    exaggeration: 3,
    showWind: false,
    selectedPoint: null,
    features: null,
    health: null,
    healthError: null,
    history: loadHistory(),
  };
}

export function reducer(state: AppState, action: Action): AppState {
  switch (action.type) {
    case 'setDay':
      return { ...state, day: action.day, targets: action.targets };
    case 'setTargets':
      return { ...state, targets: action.targets };
    case 'setAdjust':
      return { ...state, adjust: { ...state.adjust, ...action.adjust } };
    case 'resetAdjust':
      return { ...state, adjust: { ...NEUTRAL_ADJUST } };
    case 'setMode':
      return { ...state, mode: action.mode };
    case 'setClientReference':
      return { ...state, clientReference: action.value };
    case 'setCustomRequest':
      return { ...state, customRequest: action.custom };
    case 'forecastStart':
      return { ...state, forecastStatus: 'loading', forecastError: null, requestStartedAt: Date.now() };
    case 'forecastSuccess': {
      const count = action.forecast.forecasts.length;
      return {
        ...state,
        forecast: action.forecast,
        forecastStatus: 'success',
        forecastError: null,
        requestStartedAt: null,
        lastRoundTripMs: action.roundTripMs,
        forecastModified: action.modified,
        forecastAdjust: action.adjust,
        selectedHourIndex: Math.min(state.selectedHourIndex, Math.max(0, count - 1)),
      };
    }
    case 'forecastError':
      return { ...state, forecastStatus: 'error', forecastError: action.error, requestStartedAt: null };
    case 'forecastCancel':
      return { ...state, forecastStatus: state.forecast ? 'success' : 'idle', requestStartedAt: null };
    case 'clearForecast':
      return {
        ...state,
        forecast: null,
        forecastStatus: 'idle',
        forecastError: null,
        lastRoundTripMs: null,
        forecastModified: false,
        forecastAdjust: null,
        selectedHourIndex: 0,
      };
    case 'selectHour': {
      const count = state.forecast?.forecasts.length ?? 1;
      return { ...state, selectedHourIndex: Math.max(0, Math.min(count - 1, action.index)) };
    }
    case 'setVariable':
      return { ...state, variable: action.variable };
    case 'setView':
      return { ...state, view: action.view };
    case 'setExaggeration':
      return { ...state, exaggeration: action.value };
    case 'setShowWind':
      return { ...state, showWind: action.value };
    case 'selectPoint':
      return { ...state, selectedPoint: action.point };
    case 'setFeatures': {
      const modes = action.features.modes;
      const keep = modes?.some((m) => m.name === state.mode) ?? state.mode === 'full';
      return { ...state, features: action.features, mode: keep ? state.mode : action.features.defaultMode };
    }
    case 'setHealth':
      return { ...state, health: action.health, healthError: action.error };
    case 'addHistory': {
      const history = [action.entry, ...state.history.filter((e) => e.id !== action.entry.id)].slice(0, HISTORY_MAX);
      saveHistory(history);
      return { ...state, history };
    }
    case 'removeHistory': {
      const history = state.history.filter((e) => e.id !== action.id);
      saveHistory(history);
      return { ...state, history };
    }
    default:
      return state;
  }
}

interface StoreValue {
  state: AppState;
  dispatch: Dispatch<Action>;
}

const StoreContext = createContext<StoreValue | null>(null);

export function StoreProvider({ children }: { children: ReactNode }) {
  const [state, dispatch] = useReducer(reducer, undefined, initialState);
  const value = useMemo(() => ({ state, dispatch }), [state]);
  return createElement(StoreContext.Provider, { value }, children);
}

export function useStore(): StoreValue {
  const value = useContext(StoreContext);
  if (!value) throw new Error('useStore must be used inside <StoreProvider>');
  return value;
}

export const useAppState = (): AppState => useStore().state;
export const useAppDispatch = (): Dispatch<Action> => useStore().dispatch;
