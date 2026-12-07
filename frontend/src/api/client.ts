/**
 * Typed client of the model API.
 *
 * The browser calls the API same-origin through the nginx proxy: API_BASE ("/api" by default) maps to
 * http://model-api:8000. Override it at build time with VITE_API_BASE (e.g. "http://localhost:8000" when the API
 * allows the page origin in CORS_ORIGINS).
 *
 * Every call uses fetch with an AbortController: the caller's signal and a timeout (180 s for POST, 30 s otherwise)
 * both cancel it. Non-2xx answers throw ApiError (errors.ts).
 */

import { ApiError, errorFromBody } from "./errors";
import type {
  ActivitiesResponse,
  ActivityId,
  AlertParams,
  AlertsResponse,
  ForecastRequest,
  ForecastResponse,
  FrostParams,
  FrostResponse,
  GridCell,
  HealthResponse,
  MapVariable,
  ModelCardResponse,
  PointResponse,
  RecommendationsResponse,
  Uuid,
} from "./types";

/** POST /v1/forecasts runs 28 U-Nets on CPU (about 6-10 s, more on a busy machine). */
export const POST_TIMEOUT_MS = 180_000;
/** Reads hit the database (about 0.5-2.5 s each). */
export const GET_TIMEOUT_MS = 30_000;

// Written as import.meta.env so that Vite replaces it at build time; undefined outside Vite (Node scripts).
const viteEnv = (import.meta as unknown as { env?: Record<string, unknown> }).env;
const envBase = typeof viteEnv?.VITE_API_BASE === "string" ? viteEnv.VITE_API_BASE : undefined;

/** Base URL of the API, without a trailing slash. */
export const API_BASE: string = trimSlash(envBase ?? "/api");

export interface RequestOptions {
  signal?: AbortSignal | undefined;
  /** Overrides the default timeout of the call, in ms. */
  timeoutMs?: number | undefined;
}

type Query = Record<string, string | number | boolean | null | undefined>;

function trimSlash(url: string): string {
  return url.replace(/\/+$/, "");
}

function queryString(query: Query | undefined): string {
  if (!query) return "";
  const params = new URLSearchParams();
  for (const [key, value] of Object.entries(query)) {
    if (value === undefined || value === null || value === "") continue;
    params.append(key, String(value));
  }
  const text = params.toString();
  return text ? `?${text}` : "";
}

/** "35:17,10:5" from a list of cells; strings pass through. */
export function encodeCells(cells: string | GridCell[]): string {
  return typeof cells === "string" ? cells : cells.map((cell) => `${cell.row}:${cell.col}`).join(",");
}

/** Link the caller's signal and a timeout into one AbortController. */
function linkSignals(signal: AbortSignal | undefined, timeoutMs: number) {
  const controller = new AbortController();
  let timedOut = false;
  const timer = setTimeout(() => {
    timedOut = true;
    controller.abort();
  }, timeoutMs);
  const onAbort = () => controller.abort();
  if (signal) {
    if (signal.aborted) controller.abort();
    else signal.addEventListener("abort", onAbort, { once: true });
  }
  return {
    signal: controller.signal,
    timedOut: () => timedOut,
    dispose: () => {
      clearTimeout(timer);
      signal?.removeEventListener("abort", onAbort);
    },
  };
}

async function readBody(response: Response): Promise<unknown> {
  const text = await response.text();
  if (!text) return undefined;
  const type = response.headers.get("content-type") ?? "";
  if (type.includes("json")) {
    try {
      return JSON.parse(text) as unknown;
    } catch {
      return text;
    }
  }
  return text;
}

export function createApiClient(baseUrl: string = API_BASE) {
  const base = trimSlash(baseUrl);

  async function request<T>(
    method: "GET" | "POST" | "DELETE",
    path: string,
    { query, body, signal, timeoutMs }: RequestOptions & { query?: Query; body?: unknown } = {},
  ): Promise<T> {
    const url = `${base}${path}${queryString(query)}`;
    const linked = linkSignals(signal, timeoutMs ?? (method === "POST" ? POST_TIMEOUT_MS : GET_TIMEOUT_MS));
    let response: Response;
    try {
      response = await fetch(url, {
        method,
        headers: body === undefined ? { Accept: "application/json" } : {
          Accept: "application/json",
          "Content-Type": "application/json",
        },
        ...(body === undefined ? {} : { body: JSON.stringify(body) }),
        signal: linked.signal,
      });
    } catch (cause) {
      linked.dispose();
      if (linked.timedOut()) {
        const seconds = Math.max(1, Math.round((timeoutMs ?? (method === "POST" ? POST_TIMEOUT_MS : GET_TIMEOUT_MS)) / 1000));
        throw new ApiError({
          kind: "timeout",
          status: 0,
          message: `La API no respondió en ${seconds} s`,
          raw: cause,
          url,
        });
      }
      if (linked.signal.aborted) {
        throw new ApiError({ kind: "aborted", status: 0, message: "Solicitud cancelada", raw: cause, url });
      }
      throw new ApiError({
        kind: "network",
        status: 0,
        message: "No se pudo conectar con la API del modelo",
        raw: cause,
        url,
      });
    }
    try {
      const parsed = await readBody(response);
      if (!response.ok) throw errorFromBody(response.status, parsed, url);
      return parsed as T;
    } catch (error) {
      if (error instanceof ApiError) throw error;
      if (linked.timedOut() || linked.signal.aborted) {
        throw new ApiError({
          kind: linked.timedOut() ? "timeout" : "aborted",
          status: response.status,
          message: linked.timedOut() ? "La API tardó demasiado en enviar la respuesta" : "Solicitud cancelada",
          raw: error,
          url,
        });
      }
      throw new ApiError({
        kind: "parse",
        status: response.status,
        message: "Respuesta ilegible de la API",
        raw: error,
        url,
      });
    } finally {
      linked.dispose();
    }
  }

  const forecastPath = (id: Uuid) => `/v1/forecasts/${encodeURIComponent(id)}`;

  return {
    baseUrl: base,

    /** GET /health: always 200, check status / model_loaded / database. */
    health: (options?: RequestOptions) => request<HealthResponse>("GET", "/health", options),

    /** GET /v1/model: model card, input/output grids, target hours, modes (if supported). */
    model: (options?: RequestOptions) => request<ModelCardResponse>("GET", "/v1/model", options),

    /** GET /v1/activities: the 6 activities with their rules. */
    activities: (options?: RequestOptions) => request<ActivitiesResponse>("GET", "/v1/activities", options),

    /** GET /openapi.json, untyped (used by features.ts). */
    openapi: (options?: RequestOptions) => request<Record<string, unknown>>("GET", "/openapi.json", options),

    /** POST /v1/forecasts (201). Runs the model; timeout 180 s by default. */
    createForecast: (body: ForecastRequest, options?: RequestOptions) =>
      request<ForecastResponse>("POST", "/v1/forecasts", { ...options, body }),

    /** GET /v1/forecasts/{id}, full grid or only `cells` ("r:c,r:c" or a list). */
    getForecast: (id: Uuid, cells?: string | GridCell[], options?: RequestOptions) =>
      request<ForecastResponse>("GET", forecastPath(id), {
        ...options,
        query: { cells: cells === undefined ? undefined : encodeCells(cells) },
      }),

    /** DELETE /v1/forecasts/{id} (204, resolves to undefined). */
    deleteForecast: (id: Uuid, options?: RequestOptions) =>
      request<void>("DELETE", forecastPath(id), options),

    /** URL of a PNG map for an <img src>; validTime is one of forecasts[i].valid_time (default: first hour). */
    mapUrl: (id: Uuid, variable: MapVariable, validTime?: string) =>
      `${base}${forecastPath(id)}/maps/${variable}.png${queryString({ valid_time: validTime })}`,

    /** GET /v1/forecasts/{id}/point: series at the nearest WRF pixel. */
    point: (id: Uuid, lat: number, lon: number, options?: RequestOptions) =>
      request<PointResponse>("GET", `${forecastPath(id)}/point`, { ...options, query: { lat, lon } }),

    /** GET /v1/forecasts/{id}/alerts; omitted params use the server defaults. */
    alerts: (id: Uuid, params: AlertParams = {}, options?: RequestOptions) =>
      request<AlertsResponse>("GET", `${forecastPath(id)}/alerts`, { ...options, query: { ...params } }),

    /** GET /v1/forecasts/{id}/recommendations. */
    recommendations: (id: Uuid, lat: number, lon: number, activity: ActivityId, options?: RequestOptions) =>
      request<RecommendationsResponse>("GET", `${forecastPath(id)}/recommendations`, {
        ...options,
        query: { activity, lat, lon },
      }),

    /** GET /v1/forecasts/{id}/frost. Call it only when detectFeatures().frost is true (404 otherwise). */
    frost: (id: Uuid, params: FrostParams = {}, options?: RequestOptions) =>
      request<FrostResponse>("GET", `${forecastPath(id)}/frost`, { ...options, query: params }),

    /**
     * Rewrite an absolute link of a response (links.*) onto this client's base: the API builds links with the host
     * it saw, which behind the proxy is not reachable from the browser.
     */
    toApiUrl: (link: string) => {
      const parsed = new URL(link, "http://placeholder.invalid");
      return `${base}${parsed.pathname}${parsed.search}`;
    },
  };
}

export type ApiClient = ReturnType<typeof createApiClient>;

/** Default client on API_BASE. */
export const api: ApiClient = createApiClient();

export const {
  health,
  model,
  activities,
  createForecast,
  getForecast,
  deleteForecast,
  mapUrl,
  point,
  alerts,
  recommendations,
  frost,
  toApiUrl,
} = api;
