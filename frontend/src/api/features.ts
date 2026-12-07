/**
 * Runtime detection of optional API features and of the domain constants the UI needs.
 *
 * detectFeatures() reads /openapi.json and /v1/model once (memoised) and never throws: anything it cannot read falls
 * back to the values documented in app_modelo/README.md (DEFAULT_DOMAIN).
 */

import { api, type ApiClient } from "./client";
import { describeError } from "./errors";
import type { ForecastMode, ModeSpec, ModelCardResponse, QueryParamSpec, VariableKey } from "./types";

export interface NumericBound {
  min?: number | undefined;
  max?: number | undefined;
  default?: number | null | undefined;
}

export interface DomainConstants {
  /** Accepted lat of point / recommendations, inclusive (half a pixel beyond the outer pixel centres). */
  latRange: [number, number];
  /** Accepted lon of point / recommendations, inclusive. */
  lonRange: [number, number];
  /** UTC hours that can be predicted (target_times). */
  targetHoursUtc: number[];
  maxFrames: number;
  /** Recommended window: 12 UTC of D-1 to 12 UTC of D+1. */
  recommendedFrames: number;
  /** Fewest frames that give an hour without target_times (12 UTC to 01 UTC of the next day). */
  minFramesWithoutTargets: number;
  maxTargetTimes: number;
  maxClientReferenceLength: number;
  /** Accepted range of each GFS input field (rh %, t K, u and v m/s). */
  inputRanges: Record<VariableKey, [number, number]>;
  gfsGrid: { rows: number; cols: number; lats: number[]; lons: number[] };
  /** WRF output grid, row 0 = south. lats/lons are empty until /v1/model answers. */
  wrfGrid: { rows: number; cols: number; lats: number[]; lons: number[] };
  elevationRangeM: [number, number];
  /** Bounds and defaults of the alerts query. */
  alerts: { frost_c: NumericBound; wind_ms: NumericBound; dry_rh: NumericBound; max_elevation_m: NumericBound };
}

const GFS_LATS = Array.from({ length: 17 }, (_, i) => -7.25 - 0.25 * i);
const GFS_LONS = Array.from({ length: 13 }, (_, i) => -79.0 + 0.25 * i);

/** Values documented in app_modelo/README.md, used until (or if not) the live API says otherwise. */
export const DEFAULT_DOMAIN: DomainConstants = {
  latRange: [-10.2776, -8.3897],
  lonRange: [-78.0466, -77.09],
  targetHoursUtc: [0, 3, 6, 9, 12, 15, 18, 21],
  maxFrames: 96,
  recommendedFrames: 49,
  minFramesWithoutTargets: 14,
  maxTargetTimes: 32,
  maxClientReferenceLength: 128,
  inputRanges: { rh: [0, 105], t: [180, 340], u: [-75, 75], v: [-75, 75] },
  gfsGrid: { rows: 17, cols: 13, lats: GFS_LATS, lons: GFS_LONS },
  wrfGrid: { rows: 70, cols: 35, lats: [], lons: [] },
  elevationRangeM: [115.3, 5781.8],
  alerts: {
    frost_c: { min: -30, max: 15, default: 0 },
    wind_ms: { min: 0, max: 60, default: 12 },
    dry_rh: { min: 0, max: 100, default: 20 },
    max_elevation_m: { min: 115.3, default: null },
  },
};

export interface ApiFeatures {
  /** POST /v1/forecasts accepts "mode": "fast". */
  fastMode: boolean;
  /** The modes listed by /v1/model (name, default, unet_count, unets), when present. */
  modes?: ModeSpec[] | undefined;
  defaultMode: ForecastMode;
  /** GET /v1/forecasts/{id}/frost exists. */
  frost: boolean;
  /** Query parameters of the frost endpoint, as declared by the live OpenAPI. */
  frostParams?: QueryParamSpec[] | undefined;
  /** Top-level keys of the frost response schema, as declared by the live OpenAPI. */
  frostResponseFields?: string[] | undefined;
  /** Query parameters of the alerts endpoint, as declared by the live OpenAPI. */
  alertParams?: QueryParamSpec[] | undefined;
  domain: DomainConstants;
  /** The model card, when /v1/model answered. */
  model?: ModelCardResponse | undefined;
  /** What could not be read (empty when everything was detected live). */
  problems: string[];
}

type Json = Record<string, unknown>;

function isRecord(value: unknown): value is Json {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function asNumber(value: unknown): number | undefined {
  return typeof value === "number" && Number.isFinite(value) ? value : undefined;
}

/** Follow a local "#/components/schemas/X" reference. */
function resolve(spec: Json, schema: unknown): Json | undefined {
  if (!isRecord(schema)) return undefined;
  const ref = schema.$ref;
  if (typeof ref !== "string") return schema;
  let node: unknown = spec;
  for (const part of ref.replace(/^#\//, "").split("/")) node = isRecord(node) ? node[part] : undefined;
  return isRecord(node) ? node : undefined;
}

/** The non-null branch of an Optional[...] schema (anyOf [X, {type: null}]). */
function nonNull(spec: Json, schema: unknown): Json | undefined {
  const resolved = resolve(spec, schema);
  if (!resolved) return undefined;
  const branches = resolved.anyOf ?? resolved.oneOf;
  if (Array.isArray(branches)) {
    const branch = branches.find((item) => !(isRecord(item) && item.type === "null"));
    const inner = resolve(spec, branch);
    return inner ? { ...inner, default: resolved.default ?? inner.default } : undefined;
  }
  return resolved;
}

function enumOf(spec: Json, schema: unknown): unknown[] {
  const resolved = nonNull(spec, schema);
  return resolved && Array.isArray(resolved.enum) ? resolved.enum : [];
}

function findPath(spec: Json, pattern: RegExp): Json | undefined {
  const paths = spec.paths;
  if (!isRecord(paths)) return undefined;
  const key = Object.keys(paths).find((path) => pattern.test(path));
  const item = key ? paths[key] : undefined;
  return isRecord(item) && isRecord(item.get) ? item.get : undefined;
}

function queryParams(spec: Json, operation: Json | undefined): QueryParamSpec[] | undefined {
  if (!operation || !Array.isArray(operation.parameters)) return undefined;
  return operation.parameters
    .map((raw) => resolve(spec, raw))
    .filter((param): param is Json => !!param && param.in === "query" && typeof param.name === "string")
    .map((param) => {
      const schema = nonNull(spec, param.schema) ?? {};
      const description = typeof param.description === "string" ? param.description : schema.description;
      return {
        name: String(param.name),
        required: param.required === true,
        type: typeof schema.type === "string" ? schema.type : undefined,
        default: schema.default,
        minimum: asNumber(schema.minimum),
        maximum: asNumber(schema.maximum),
        enum: Array.isArray(schema.enum) ? schema.enum : undefined,
        description: typeof description === "string" ? description : undefined,
      };
    });
}

function responseFields(spec: Json, operation: Json | undefined): string[] | undefined {
  const responses = operation && isRecord(operation.responses) ? operation.responses : undefined;
  const ok = responses && resolve(spec, responses["200"]);
  const content = ok && isRecord(ok.content) ? ok.content["application/json"] : undefined;
  const schema = isRecord(content) ? resolve(spec, content.schema) : undefined;
  return schema && isRecord(schema.properties) ? Object.keys(schema.properties) : undefined;
}

function bound(param: QueryParamSpec | undefined, fallback: NumericBound): NumericBound {
  if (!param) return fallback;
  return {
    min: param.minimum ?? fallback.min,
    max: param.maximum ?? fallback.max,
    default: typeof param.default === "number" ? param.default : fallback.default,
  };
}

function range(min: number | undefined, max: number | undefined, fallback: [number, number]): [number, number] {
  return min !== undefined && max !== undefined ? [min, max] : fallback;
}

/** Combine the OpenAPI document and the model card (either may be missing) into ApiFeatures. */
export function buildFeatures(spec: Json | undefined, card: ModelCardResponse | undefined, problems: string[] = [])
  : ApiFeatures {
  const domain: DomainConstants = structuredClone(DEFAULT_DOMAIN);
  let fastFromSpec = false;
  let alertParams: QueryParamSpec[] | undefined;
  let frostOperation: Json | undefined;

  if (spec) {
    const schemas = isRecord(spec.components) && isRecord(spec.components.schemas) ? spec.components.schemas : {};
    const request = resolve(spec, schemas.ForecastRequest);
    const modeSchema = request && isRecord(request.properties) ? request.properties.mode : undefined;
    fastFromSpec = enumOf(spec, modeSchema).includes("fast");

    const point = queryParams(spec, findPath(spec, /^\/v1\/forecasts\/\{[^}]+\}\/point$/));
    const lat = point?.find((param) => param.name === "lat");
    const lon = point?.find((param) => param.name === "lon");
    domain.latRange = range(lat?.minimum, lat?.maximum, domain.latRange);
    domain.lonRange = range(lon?.minimum, lon?.maximum, domain.lonRange);

    alertParams = queryParams(spec, findPath(spec, /^\/v1\/forecasts\/\{[^}]+\}\/alerts$/));
    const byName = (name: string) => alertParams?.find((param) => param.name === name);
    domain.alerts = {
      frost_c: bound(byName("frost_c"), domain.alerts.frost_c),
      wind_ms: bound(byName("wind_ms"), domain.alerts.wind_ms),
      dry_rh: bound(byName("dry_rh"), domain.alerts.dry_rh),
      max_elevation_m: bound(byName("max_elevation_m"), domain.alerts.max_elevation_m),
    };

    frostOperation = findPath(spec, /^\/v1\/forecasts\/\{[^}]+\}\/frost$/);
  }

  if (card) {
    const { input, output } = card;
    if (input.target_hours_utc?.length) domain.targetHoursUtc = [...input.target_hours_utc];
    if (input.max_frames) domain.maxFrames = input.max_frames;
    for (const variable of input.variables ?? []) {
      if (variable.valid_range && variable.name in domain.inputRanges) {
        domain.inputRanges[variable.name as VariableKey] = [variable.valid_range[0], variable.valid_range[1]];
      }
    }
    domain.gfsGrid = { rows: input.grid.rows, cols: input.grid.cols, lats: input.grid.lats, lons: input.grid.lons };
    domain.wrfGrid = { rows: output.grid.rows, cols: output.grid.cols, lats: output.grid.lats, lons: output.grid.lons };
    domain.elevationRangeM = [output.elevation_range_m[0], output.elevation_range_m[1]];
  }

  const modes = card?.modes?.length ? card.modes : undefined;
  const fastMode = fastFromSpec || !!modes?.some((mode) => mode.name === "fast");
  const defaultMode = modes?.find((mode) => mode.default)?.name ?? "full";

  return {
    fastMode,
    modes,
    defaultMode,
    frost: !!frostOperation,
    frostParams: frostOperation ? queryParams(spec ?? {}, frostOperation) : undefined,
    frostResponseFields: frostOperation ? responseFields(spec ?? {}, frostOperation) : undefined,
    alertParams,
    domain,
    model: card,
    problems,
  };
}

let cached: Promise<ApiFeatures> | undefined;

/**
 * Detect the optional features once per page load (pass refresh = true to read again). A partial answer (some
 * request failed) is not memoised. Never rejects.
 */
export function detectFeatures(client: ApiClient = api, refresh = false): Promise<ApiFeatures> {
  if (!cached || refresh) {
    cached = (async () => {
      const problems: string[] = [];
      const [spec, card] = await Promise.all([
        client.openapi().catch((error: unknown) => {
          problems.push(`openapi.json: ${describeError(error)}`);
          return undefined;
        }),
        client.model().catch((error: unknown) => {
          problems.push(`/v1/model: ${describeError(error)}`);
          return undefined;
        }),
      ]);
      // Do not memoise a partial answer: the next call tries again (e.g. while model-api is starting).
      if (problems.length) cached = undefined;
      return buildFeatures(spec, card, problems);
    })();
  }
  return cached;
}

/** True when lat/lon fall inside the accepted domain (inclusive). */
export function isInsideDomain(lat: number, lon: number, domain: DomainConstants = DEFAULT_DOMAIN): boolean {
  return lat >= domain.latRange[0] && lat <= domain.latRange[1] && lon >= domain.lonRange[0]
    && lon <= domain.lonRange[1];
}
