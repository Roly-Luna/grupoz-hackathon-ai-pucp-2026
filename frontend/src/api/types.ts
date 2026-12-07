/**
 * Types of every request and response of the model API (app_modelo/service/schemas.py).
 *
 * Field names, optionality and literal values were checked against the live /openapi.json and the captured
 * responses in app_modelo/examples/responses/. Date-times are ISO 8601 strings in UTC ("2024-07-10T12:00:00Z"),
 * except the *_local fields, which carry the America/Lima offset ("2024-07-10T07:00:00-05:00").
 */

/** ISO 8601 date-time string. */
export type IsoDateTime = string;
/** UUID string (8-4-4-4-12 hexadecimal digits). */
export type Uuid = string;

/** Variable keys of the GFS input and the WRF output. */
export type VariableKey = "rh" | "t" | "u" | "v";
/** Maps that can be drawn as PNG. */
export type MapVariable = "rh" | "t" | "wind";
/** Inference mode of POST /v1/forecasts ("fast" may be missing on older servers; see features.ts). */
export type ForecastMode = "full" | "fast";
export type ActivityId =
  | "spraying"
  | "frost_protection"
  | "mountaineering"
  | "drone_flight"
  | "crop_drying"
  | "outdoor_works";
export type ActivityStatus = "good" | "fair" | "poor";
export type RuleVariable = "t_c" | "rh" | "wind_speed_ms" | "wind_chill_c";
export type AlertLevel = "none" | "low" | "moderate" | "high";

/** A 2-D field as nested lists: rows first. */
export type Matrix = number[][];

// ------------------------------------------------------------------------------------------------ errors

/** Error envelope of every 4xx/5xx raised by the service: {"detail": {"message", "errors"}}. */
export interface ErrorDetail {
  message: string;
  /** One line per offending item; validation lines start with body. / query. / path. */
  errors: string[];
}

export interface ErrorResponse {
  detail: ErrorDetail;
}

/** One item of FastAPI's default validation list (only if the custom handler is ever bypassed). */
export interface FastApiValidationItem {
  loc: (string | number)[];
  msg: string;
  type: string;
  input?: unknown;
  ctx?: Record<string, unknown>;
}

// ------------------------------------------------------------------------------------------------ system

/** GET /health. Always 200; the state is in the body. */
export interface HealthResponse {
  status: "ok" | "degraded";
  model_loaded: boolean;
  database: "ok" | "unavailable";
}

// ------------------------------------------------------------------------------------------------ model card

export interface ModelRef {
  name: string;
  version: string;
}

export interface ModelMember {
  name: string;
  models: string[];
  /** Effective weight in the final blend at the hours where it is used. */
  weight: number;
  /** "03-21" or "00". */
  hours_utc: string;
  description: string;
}

export interface ModeUNet {
  name: string;
  family: "standard" | "ic";
  weight: number;
}

export interface ModeSpec {
  name: ForecastMode;
  default: boolean;
  description: string;
  unet_count: number;
  unets: ModeUNet[];
}

export interface ContextRequirement {
  context_hours_before: number;
  context_hours_after: number;
  needs_full_utc_day: boolean;
}

export interface VariableSpec {
  name: string;
  unit: string;
  description: string;
  /** Accepted input range [min, max]; null for output variables. */
  valid_range: [number, number] | null;
}

export interface GfsGridSpec {
  rows: number;
  cols: number;
  row_order: "north_to_south";
  col_order: "west_to_east";
  /** 17 latitudes, -7.25 (north) to -11.25 (south). */
  lats: number[];
  /** 13 longitudes, -79.0 (west) to -76.0 (east). */
  lons: number[];
}

export interface WrfGridSpec {
  rows: number;
  cols: number;
  row_order: "south_to_north";
  col_order: "west_to_east";
  /** 70 pixel-centre latitudes, south to north. */
  lats: number[];
  /** 35 pixel-centre longitudes, west to east. */
  lons: number[];
}

export interface InputSpec {
  grid: GfsGridSpec;
  variables: VariableSpec[];
  frames: string;
  max_frames: number;
  target_hours_utc: number[];
  context_hours_before: number;
  context_hours_after: number;
  needs_full_utc_day: boolean;
  context_00_utc: ContextRequirement;
  recommended_window: string;
}

export interface OutputSpec {
  grid: WrfGridSpec;
  variables: VariableSpec[];
  /** [lowest, highest] pixel terrain height in metres (115.3, 5781.8). */
  elevation_range_m: [number, number];
}

/** GET /v1/model. `modes` exists only on servers with the fast mode. */
export interface ModelCardResponse {
  name: string;
  version: string;
  description: string;
  kaggle_public_score: number;
  recipe: string;
  members: ModelMember[];
  modes?: ModeSpec[];
  input: InputSpec;
  output: OutputSpec;
}

// ------------------------------------------------------------------------------------------------ forecasts

/** One hourly GFS frame: four 17 x 13 fields (row 0 = north, column 0 = west). */
export interface GfsFrame {
  /** Relative humidity, %, each value in [0, 105]. */
  rh: Matrix;
  /** Temperature, K, each value in [180, 340]. */
  t: Matrix;
  /** West-to-east wind, m/s, each value in [-75, 75]. */
  u: Matrix;
  /** South-to-north wind, m/s, each value in [-75, 75]. */
  v: Matrix;
}

export interface GfsInput {
  /** Valid time of frame 0: whole UTC hour. Frame i is valid at start_time + i h. */
  start_time: IsoDateTime;
  /** 1 to 96 consecutive hourly frames (14+ without target_times; 49 recommended). */
  frames: GfsFrame[];
}

export interface GridCell {
  /** 0 (south) to 69 (north). */
  row: number;
  /** 0 (west) to 34 (east). */
  col: number;
}

/** Body of POST /v1/forecasts. No extra fields are accepted. */
export interface ForecastRequest {
  gfs: GfsInput;
  /** 1 to 32 whole UTC hours among 00, 03, ..., 21 inside the window. Omit for every hour with full context. */
  target_times?: IsoDateTime[] | undefined;
  /** 1 to 2450 WRF pixels. Omit for the full 70 x 35 grid. */
  cells?: GridCell[] | undefined;
  /** Up to 128 characters. */
  client_reference?: string | undefined;
  /** Only send it when features.fastMode is true; omit for the default (full). */
  mode?: ForecastMode | undefined;
}

export interface ValueSummary {
  min: number;
  mean: number;
  max: number;
}

export interface FieldSummary {
  rh: ValueSummary;
  t: ValueSummary;
  u: ValueSummary;
  v: ValueSummary;
}

/** Four 70 x 35 maps, row 0 = south, column 0 = west. rh %, t K, u and v m/s. */
export interface GridFields {
  rh: Matrix;
  t: Matrix;
  u: Matrix;
  v: Matrix;
}

export interface CellForecast {
  row: number;
  col: number;
  lat: number;
  lon: number;
  elevation_m: number;
  rh: number;
  /** Kelvin. */
  t: number;
  u: number;
  v: number;
}

/** One predicted hour: `grid` without cells, `cells` with cells (never both). */
export interface ForecastFrame {
  valid_time: IsoDateTime;
  /** Over the full grid, even when only some cells were requested. t in K. */
  summary: FieldSummary;
  grid?: GridFields;
  cells?: CellForecast[];
}

export interface InputWindow {
  start_time: IsoDateTime;
  /** Valid time of the last frame. */
  end_time: IsoDateTime;
  /** Number of frames. */
  hours: number;
}

/** Absolute PNG URLs of one valid time. They carry the host the API saw; prefer client.mapUrl() behind a proxy. */
export interface MapLinks {
  valid_time: IsoDateTime;
  rh: string;
  t: string;
  wind: string;
}

export interface ForecastLinks {
  self: string;
  /** links.maps[i] corresponds to forecasts[i]. */
  maps: MapLinks[];
  /** Template with {lat} and {lon}. */
  point: string;
  alerts: string;
  /** Template with {activity}, {lat} and {lon}. */
  recommendations: string;
  activities: string;
}

/**
 * Body of POST /v1/forecasts (201) and GET /v1/forecasts/{id} (200). Serialized without null fields:
 * client_reference, mode and grid are absent rather than null.
 */
export interface ForecastResponse {
  forecast_id: Uuid;
  created_at: IsoDateTime;
  model: ModelRef;
  client_reference?: string;
  /** Present only for fast forecasts ("fast"); absent for full ones. */
  mode?: ForecastMode;
  input: InputWindow;
  /** Model time only, in ms. */
  latency_ms: number;
  units: Record<string, string>;
  /** Present when the full grid is returned (no cells). */
  grid?: WrfGridSpec;
  /** One line per target hour that lacked context; empty when none. */
  warnings: string[];
  forecasts: ForecastFrame[];
  links: ForecastLinks;
}

// ------------------------------------------------------------------------------------------------ point

export interface PointLocation {
  requested_lat: number;
  requested_lon: number;
  row: number;
  col: number;
  lat: number;
  lon: number;
  elevation_m: number;
  distance_km: number;
}

export interface PointConditions {
  valid_time: IsoDateTime;
  t_k: number;
  t_c: number;
  rh: number;
  dew_point_c: number;
  wind_speed_ms: number;
  /** Where the wind blows from, degrees clockwise from north. */
  wind_direction_deg: number;
  u: number;
  v: number;
}

/** GET /v1/forecasts/{id}/point. */
export interface PointResponse {
  forecast_id: Uuid;
  model: ModelRef;
  location: PointLocation;
  series: PointConditions[];
}

// ------------------------------------------------------------------------------------------------ alerts

/** Query of GET /v1/forecasts/{id}/alerts; every field optional (server defaults 0 / 12 / 20 / all pixels). */
export interface AlertParams {
  /** °C, -30 to 15, default 0. Frost where T < frost_c. */
  frost_c?: number | undefined;
  /** m/s, 0 to 60, default 12. Strong wind where speed > wind_ms. */
  wind_ms?: number | undefined;
  /** %, 0 to 100, default 20. Dry air where RH < dry_rh. */
  dry_rh?: number | undefined;
  /** m, >= 115.3, default none (all pixels). Only pixels at or below it count. */
  max_elevation_m?: number | null | undefined;
}

/** Thresholds echoed in the alerts response (all four keys always present). */
export interface AlertThresholds {
  frost_c: number;
  wind_ms: number;
  dry_rh: number;
  max_elevation_m: number | null;
}

export interface WorstPixel {
  row: number;
  col: number;
  lat: number;
  lon: number;
  elevation_m: number;
  value: number;
  /** "°C", "m/s" or "%". */
  unit: string;
}

export interface HazardSummary {
  pixels: number;
  area_pct: number;
  /** null when no pixel is beyond the threshold. */
  worst: WorstPixel | null;
}

export interface AlertFrame {
  valid_time: IsoDateTime;
  level: AlertLevel;
  frost: HazardSummary;
  strong_wind: HazardSummary;
  dry_air: HazardSummary;
}

/** GET /v1/forecasts/{id}/alerts. */
export interface AlertsResponse {
  forecast_id: Uuid;
  model: ModelRef;
  thresholds: AlertThresholds;
  pixels_considered: number;
  rules: string;
  overall_level: AlertLevel;
  times: AlertFrame[];
}

// ------------------------------------------------------------------------------------------------ activities

export interface RuleSpec {
  variable: RuleVariable;
  unit: string;
  label: string;
  ideal_min: number | null;
  ideal_max: number | null;
  tolerated_min: number | null;
  tolerated_max: number | null;
}

export interface ActivitySpec {
  id: ActivityId;
  name: string;
  for_whom: string;
  looks_for: string;
  rules: RuleSpec[];
}

/** GET /v1/activities. */
export interface ActivitiesResponse {
  method: string;
  activities: ActivitySpec[];
}

export interface ActivityRef {
  id: ActivityId;
  name: string;
}

export interface SiteValues {
  t_c: number;
  rh: number;
  wind_speed_ms: number;
  wind_chill_c: number;
}

export interface ActivityHour {
  valid_time: IsoDateTime;
  local_time: IsoDateTime;
  /** 0 to 1. */
  score: number;
  status: ActivityStatus;
  conditions: SiteValues;
  /** e.g. "viento 2.1 m/s ✓". */
  reasons: string[];
}

export interface ActivityWindow {
  start: IsoDateTime;
  end: IsoDateTime;
  start_local: IsoDateTime;
  end_local: IsoDateTime;
  slots: number;
  /** "good", or "fair" when no hour is good. */
  quality: ActivityStatus;
  score: number;
}

export interface AvoidHour {
  valid_time: IsoDateTime;
  local_time: IsoDateTime;
  reasons: string[];
}

/** GET /v1/forecasts/{id}/recommendations. */
export interface RecommendationsResponse {
  forecast_id: Uuid;
  model: ModelRef;
  activity: ActivityRef;
  method: string;
  location: PointLocation;
  /** One sentence in Spanish. */
  summary: string;
  /** frost_protection only; null otherwise (always present). */
  act_before: IsoDateTime | null;
  act_before_local: IsoDateTime | null;
  best_windows: ActivityWindow[];
  avoid: AvoidHour[];
  times: ActivityHour[];
}

// ------------------------------------------------------------------------------------------------ frost (optional)

/** Query of GET /v1/forecasts/{id}/frost; the real parameter names come from features.frostParams. */
export type FrostParams = Record<string, string | number | boolean | null | undefined>;

/**
 * GET /v1/forecasts/{id}/frost, only when features.frost is true. The endpoint is newer than this client, so only
 * the fields shared by every product response are typed; read the rest defensively (features.frostResponseFields
 * lists the top-level keys declared by the live OpenAPI schema).
 */
export interface FrostResponse {
  forecast_id: Uuid;
  model: ModelRef;
  [key: string]: unknown;
}

// ------------------------------------------------------------------------------------------------ OpenAPI introspection

/** A query parameter as declared by the live OpenAPI document. */
export interface QueryParamSpec {
  name: string;
  required: boolean;
  type?: string | undefined;
  default?: unknown;
  minimum?: number | undefined;
  maximum?: number | undefined;
  enum?: unknown[] | undefined;
  description?: string | undefined;
}
