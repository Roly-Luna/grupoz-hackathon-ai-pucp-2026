/** Types of the static data assets in public/data (written by scripts/export_assets.py). */

/** The four GFS / WRF variables, in the order of the cube's last axis. */
export type GfsVariable = 'rh' | 't' | 'u' | 'v';

export const GFS_VARIABLES: readonly GfsVariable[] = ['rh', 't', 'u', 'v'];

export const GFS_ROWS = 17;
export const GFS_COLS = 13;
export const WRF_ROWS = 70;
export const WRF_COLS = 35;

/** A GFS field as the API wants it: 17 rows (row 0 = north) x 13 columns (column 0 = west). */
export type GfsField = number[][];

/** One hourly GFS frame of POST /v1/forecasts: RH %, T K, U m/s, V m/s. */
export interface GfsFrame {
  rh: GfsField;
  t: GfsField;
  u: GfsField;
  v: GfsField;
}

export interface DayWindow {
  /** Index of the first frame (12 UTC of D-1) in the cube. */
  startIndex: number;
  /** ISO time of the first frame, the request's gfs.start_time. */
  startTime: string;
  /** ISO time of the last frame (12 UTC of D+1). */
  endTime: string;
  /** Number of consecutive hourly frames (49). */
  frames: number;
}

export interface GfsMeta {
  source: string;
  file: string;
  dtype: 'float32';
  byteOrder: 'little-endian';
  layout: string;
  /** [frames, 17, 13, 4]. */
  shape: [number, number, number, number];
  variables: GfsVariable[];
  units: Record<GfsVariable, string>;
  rowOrder: 'north_to_south';
  colOrder: 'west_to_east';
  rowOrderNote: string;
  /** Hourly valid times, ISO UTC. Not continuous: missing days are skipped. */
  times: string[];
  timesNote: string;
  targetHoursUtc: number[];
  /** Days (YYYY-MM-DD) whose full 49-frame window D-1 12Z..D+1 12Z is in the cube. */
  validDays: string[];
  windows: Record<string, DayWindow>;
  windowRule: { description: string; hoursBeforeDay: number; hoursAfterDay: number; frames: number };
  localTime: { zone: string; utcOffsetHours: number };
}

export interface GfsCube {
  meta: GfsMeta;
  /** Hourly valid times (ISO UTC), one per frame. */
  times: string[];
  /** Raw data, C order (frame, row, col, variable). */
  cube: Float32Array;
  /** Value at a frame index (into times), variable, GFS row (0 = north) and column (0 = west). */
  get(frameIdx: number, variable: GfsVariable | number, row: number, col: number): number;
  /** One frame as 17 x 13 nested arrays (unrounded). */
  frame(frameIdx: number): GfsFrame;
  /** Frame index of an ISO valid time, or -1. */
  indexOf(time: string): number;
}

export interface WrfGrid {
  rows: 70;
  cols: 35;
  rowOrder: 'south_to_north';
  colOrder: 'west_to_east';
  rowOrderNote: string;
  /** Latitude of each WRF row, south to north (70). */
  lats: number[];
  /** Longitude of each WRF column, west to east (35). */
  lons: number[];
  /** Terrain height in metres, [row 0 = south][col 0 = west]. */
  dem: number[][];
  demUnit: 'm';
  elevationRangeM: [number, number];
  /** Latitudes accepted by point / recommendations (inclusive). */
  latRange: [number, number];
  lonRange: [number, number];
  latRangeNote: string;
}

export interface GfsGrid {
  rows: 17;
  cols: 13;
  rowOrder: 'north_to_south';
  colOrder: 'west_to_east';
  rowOrderNote: string;
  /** Latitude of each GFS row, north to south (17). */
  lats: number[];
  /** Longitude of each GFS column, west to east (13). */
  lons: number[];
}

/** grid.json as written by the export script. */
export interface GridJson {
  source: string;
  wrf: WrfGrid;
  gfs: GfsGrid;
  /** [WRF row 0 = south][col]: flat index gfsRow * 13 + gfsCol of the nearest GFS cell. */
  nearestGfs: number[][];
  nearestGfsNote: string;
  kmPerDegreeLat: number;
  kmPerDegreeLonEquator: number;
}

/** grid.json plus flat typed arrays (index = row * 35 + col, row 0 = south). */
export interface Grid extends GridJson {
  demFlat: Float32Array;
  nearestGfsFlat: Int32Array;
}

export interface Place {
  name: string;
  lat: number;
  lon: number;
  /** Nearest WRF pixel row (0 = south). */
  row: number;
  /** Nearest WRF pixel column (0 = west). */
  col: number;
  /** Mean terrain height of that 3 km pixel, m. */
  elevationM: number;
  /** Distance from the site to the pixel centre, km. */
  distanceKm: number;
}

export interface Pixel {
  /** WRF row, 0 = south. */
  row: number;
  /** WRF column, 0 = west. */
  col: number;
  /** Pixel centre latitude. */
  lat: number;
  /** Pixel centre longitude. */
  lon: number;
  elevationM: number;
}

export interface NearestPixel extends Pixel {
  requestedLat: number;
  requestedLon: number;
  distanceKm: number;
}

/** Inference mode of POST /v1/forecasts (only sent when the API lists it in GET /v1/model). */
export type ForecastModeName = 'full' | 'fast';

/** Body of POST /v1/forecasts. */
export interface ForecastRequestBody {
  gfs: { start_time: string; frames: GfsFrame[] };
  target_times?: string[];
  cells?: { row: number; col: number }[];
  client_reference?: string;
  mode?: ForecastModeName;
}
