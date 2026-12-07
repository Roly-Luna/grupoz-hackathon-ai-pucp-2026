/**
 * Typed error thrown by every client call.
 *
 * The service answers 4xx/5xx with {"detail": {"message", "errors": []}}. FastAPI's default validation body,
 * {"detail": [{"loc", "msg", "type"}]}, and plain-text or HTML bodies (e.g. a 502 from the nginx proxy while
 * model-api restarts) are normalised to the same shape.
 */

import type { ErrorResponse, FastApiValidationItem } from "./types";

/** http = the server answered 4xx/5xx; timeout, aborted and network = no HTTP answer (status 0). */
export type ApiErrorKind = "http" | "timeout" | "aborted" | "network" | "parse";

export class ApiError extends Error {
  readonly kind: ApiErrorKind;
  /** HTTP status, or 0 when there was no HTTP answer. */
  readonly status: number;
  /** One line per offending item, as sent by the server. */
  readonly errors: string[];
  /** The parsed JSON body, the raw text when it was not JSON, or the underlying error. */
  readonly raw: unknown;
  readonly url: string;

  constructor(init: {
    kind: ApiErrorKind;
    status: number;
    message: string;
    errors?: string[];
    raw?: unknown;
    url: string;
  }) {
    super(init.message);
    this.name = "ApiError";
    this.kind = init.kind;
    this.status = init.status;
    this.errors = init.errors ?? [];
    this.raw = init.raw;
    this.url = init.url;
  }

  /** True for 422 (validation or business rule, e.g. target_times outside the window). */
  get isValidation(): boolean {
    return this.status === 422;
  }

  get isNotFound(): boolean {
    return this.status === 404;
  }

  /** 503 (model not loaded / database unavailable) or a proxy error (502, 504): worth retrying later. */
  get isUnavailable(): boolean {
    return this.status === 503 || this.status === 502 || this.status === 504;
  }
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function isServiceError(body: unknown): body is ErrorResponse {
  return isRecord(body) && isRecord(body.detail) && typeof body.detail.message === "string";
}

function isValidationList(detail: unknown): detail is FastApiValidationItem[] {
  return Array.isArray(detail) && detail.every((item) => isRecord(item) && typeof item.msg === "string");
}

/** "body.gfs.frames.0.rh: List should have ..." like the service's own handler. */
function formatValidationItem(item: FastApiValidationItem): string {
  const location = Array.isArray(item.loc) ? item.loc.join(".") : "";
  return location ? `${location}: ${item.msg}` : item.msg;
}

/** Spanish fallback messages (UI text) for bodies without a server message. */
const STATUS_TEXT: Record<number, string> = {
  400: "Solicitud incorrecta",
  404: "No encontrado",
  413: "La solicitud es demasiado grande",
  422: "Datos de entrada inválidos",
  500: "Error interno del servidor",
  502: "No se puede conectar con la API del modelo",
  503: "Servicio no disponible por ahora",
  504: "La API del modelo no respondió a tiempo",
};

/**
 * Build the ApiError of a non-2xx response from its body.
 *
 * @param status HTTP status.
 * @param body Parsed JSON, or the raw text when the body was not JSON.
 * @param url The requested URL.
 */
export function errorFromBody(status: number, body: unknown, url: string): ApiError {
  if (isServiceError(body)) {
    const errors = Array.isArray(body.detail.errors) ? body.detail.errors.map(String) : [];
    return new ApiError({ kind: "http", status, message: body.detail.message, errors, raw: body, url });
  }
  if (isRecord(body) && isValidationList(body.detail)) {
    return new ApiError({
      kind: "http",
      status,
      message: STATUS_TEXT[422] ?? "Datos de entrada inválidos",
      errors: body.detail.map(formatValidationItem),
      raw: body,
      url,
    });
  }
  if (isRecord(body) && typeof body.detail === "string") {
    return new ApiError({ kind: "http", status, message: body.detail, raw: body, url });
  }
  const message = STATUS_TEXT[status] ?? `HTTP ${status}`;
  return new ApiError({ kind: "http", status, message, raw: body, url });
}

/** Human-readable one-liner: message plus the first error lines. */
export function describeError(error: unknown, maxLines = 3): string {
  if (error instanceof ApiError) {
    const lines = error.errors.slice(0, maxLines);
    const more = error.errors.length > maxLines ? ` (+${error.errors.length - maxLines})` : "";
    return lines.length ? `${error.message}: ${lines.join("; ")}${more}` : error.message;
  }
  return error instanceof Error ? error.message : String(error);
}
