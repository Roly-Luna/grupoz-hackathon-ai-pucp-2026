/**
 * In-memory cache of panel requests, keyed by (endpoint, forecastId, params).
 *
 * Forecast GETs are immutable on the server (ETag + Cache-Control immutable), so a resolved answer never goes stale
 * while the forecast exists. Errors are not cached: a retry hits the API again. Concurrent callers with the same key
 * share one in-flight request.
 */

import { useCallback, useEffect, useRef, useState } from 'react';
import { ApiError } from '../api/index.ts';

const resolved = new Map<string, unknown>();
const inFlight = new Map<string, Promise<unknown>>();
const MAX_ENTRIES = 200;

/**
 * Timeout of the panel GETs. Each one loads the stored forecast from the database; on a busy server (POSTs or other
 * clients) they can queue for tens of seconds, so the client default of 30 s is too short here.
 */
export const PANEL_TIMEOUT_MS = 90_000;

function remember(key: string, value: unknown) {
  if (resolved.size >= MAX_ENTRIES) {
    const oldest = resolved.keys().next().value;
    if (oldest !== undefined) resolved.delete(oldest);
  }
  resolved.set(key, value);
}

/** Drop every cached answer of a forecast (call it after DELETE). */
export function forgetForecast(forecastId: string) {
  for (const key of [...resolved.keys()]) if (key.includes(forecastId)) resolved.delete(key);
}

export function cachedFetch<T>(key: string, fetcher: () => Promise<T>): Promise<T> {
  if (resolved.has(key)) return Promise.resolve(resolved.get(key) as T);
  const pending = inFlight.get(key);
  if (pending) return pending as Promise<T>;
  const promise = fetcher()
    .then((value) => {
      remember(key, value);
      return value;
    })
    .finally(() => inFlight.delete(key));
  inFlight.set(key, promise);
  return promise;
}

export type QueryState<T> =
  | { status: 'idle'; data: undefined; error: undefined }
  | { status: 'loading'; data: T | undefined; error: undefined }
  | { status: 'success'; data: T; error: undefined }
  | { status: 'error'; data: T | undefined; error: unknown };

/**
 * Run `fetcher` for `key` (null = nothing to fetch). While a new key loads, the previous data stays available as
 * `data` so panels can dim it instead of flashing an empty state.
 */
export function useCachedQuery<T>(key: string | null, fetcher: () => Promise<T>) {
  const [state, setState] = useState<QueryState<T>>(() =>
    key !== null && resolved.has(key)
      ? { status: 'success', data: resolved.get(key) as T, error: undefined }
      : { status: 'idle', data: undefined, error: undefined },
  );
  const [attempt, setAttempt] = useState(0);
  const fetcherRef = useRef(fetcher);
  fetcherRef.current = fetcher;

  useEffect(() => {
    if (key === null) {
      setState({ status: 'idle', data: undefined, error: undefined });
      return;
    }
    if (resolved.has(key)) {
      setState({ status: 'success', data: resolved.get(key) as T, error: undefined });
      return;
    }
    let live = true;
    setState((prev) => ({ status: 'loading', data: prev.data, error: undefined }));
    // A busy or restarting model-api answers 502/503/504: retry twice, 3 s apart, before showing the error.
    const fetchWithRetry = (left: number): Promise<T> =>
      fetcherRef.current().catch((error: unknown) => {
        const transient = error instanceof ApiError && (error.isUnavailable || error.kind === 'network');
        if (!transient || left <= 0 || !live) throw error;
        return new Promise<T>((resolve, reject) => {
          // Not cleared on unmount: the shared in-flight promise must always settle.
          setTimeout(() => fetchWithRetry(left - 1).then(resolve, reject), 3000);
        });
      });
    cachedFetch(key, () => fetchWithRetry(2)).then(
      (data) => {
        if (live) setState({ status: 'success', data, error: undefined });
      },
      (error: unknown) => {
        if (!live || (error instanceof ApiError && error.kind === 'aborted')) return;
        setState((prev) => ({ status: 'error', data: prev.data, error }));
      },
    );
    return () => {
      live = false;
    };
  }, [key, attempt]);

  const retry = useCallback(() => setAttempt((n) => n + 1), []);
  return { ...state, retry };
}

/** The value, updated only after it has been stable for `delayMs`. */
export function useDebounced<T>(value: T, delayMs: number): T {
  const [debounced, setDebounced] = useState(value);
  useEffect(() => {
    const timer = setTimeout(() => setDebounced(value), delayMs);
    return () => clearTimeout(timer);
  }, [value, delayMs]);
  return debounced;
}
