/**
 * Grid geometry (public/data/grid.json): the WRF 70 x 35 grid (row 0 = south, column 0 = west), the GFS 17 x 13
 * grid (row 0 = north) and the WRF pixel -> nearest GFS cell map.
 */

import { cached, fetchJson } from './assets.ts';
import {
  GFS_COLS,
  WRF_COLS,
  WRF_ROWS,
  type GfsFrame,
  type GfsVariable,
  type Grid,
  type GridJson,
  type NearestPixel,
  type Pixel,
} from './types.ts';

/** Add flat typed arrays to grid.json (pure; used by the loader and by tests). */
export function createGrid(json: GridJson): Grid {
  const demFlat = new Float32Array(WRF_ROWS * WRF_COLS);
  const nearestGfsFlat = new Int32Array(WRF_ROWS * WRF_COLS);
  for (let r = 0; r < WRF_ROWS; r++) {
    for (let c = 0; c < WRF_COLS; c++) {
      demFlat[r * WRF_COLS + c] = json.wrf.dem[r][c];
      nearestGfsFlat[r * WRF_COLS + c] = json.nearestGfs[r][c];
    }
  }
  return { ...json, demFlat, nearestGfsFlat };
}

export const loadGrid = cached(async (): Promise<Grid> => createGrid(await fetchJson<GridJson>('grid.json')));

/** Index of the nearest axis value; the first one wins a tie, like numpy's argmin in the API. */
function nearestIndex(axis: readonly number[], value: number): number {
  let best = 0;
  let bestDist = Infinity;
  for (let i = 0; i < axis.length; i++) {
    const d = Math.abs(axis[i] - value);
    if (d < bestDist) {
      best = i;
      bestDist = d;
    }
  }
  return best;
}

/** Equirectangular distance in km, as distance_km in app_modelo/service/core/products.py. */
export function distanceKm(grid: Grid, latA: number, lonA: number, latB: number, lonB: number): number {
  const dy = (latB - latA) * grid.kmPerDegreeLat;
  const dx = (lonB - lonA) * grid.kmPerDegreeLonEquator * Math.cos((((latA + latB) / 2) * Math.PI) / 180);
  return Math.hypot(dx, dy);
}

/** Whether point / recommendations accept the coordinate (the API's LAT_RANGE x LON_RANGE, inclusive). */
export function isInsideDomain(grid: Grid, lat: number, lon: number): boolean {
  const [latLo, latHi] = grid.wrf.latRange;
  const [lonLo, lonHi] = grid.wrf.lonRange;
  return lat >= latLo && lat <= latHi && lon >= lonLo && lon <= lonHi;
}

/** Centre and terrain height of a WRF pixel (row 0 = south, column 0 = west). */
export function pixelToLatLon(grid: Grid, row: number, col: number): Pixel {
  if (row < 0 || row >= WRF_ROWS || col < 0 || col >= WRF_COLS) {
    throw new RangeError(`Píxel ${row}:${col} fuera de la malla 70x35`);
  }
  return { row, col, lat: grid.wrf.lats[row], lon: grid.wrf.lons[col], elevationM: grid.wrf.dem[row][col] };
}

/**
 * The WRF pixel the API uses for a coordinate (nearest row latitude, nearest column longitude, as nearest_pixel in
 * products.py), or null outside the accepted domain (the API answers 422 there).
 */
export function latLonToPixel(grid: Grid, lat: number, lon: number): NearestPixel | null {
  if (!isInsideDomain(grid, lat, lon)) return null;
  const pixel = pixelToLatLon(grid, nearestIndex(grid.wrf.lats, lat), nearestIndex(grid.wrf.lons, lon));
  return { ...pixel, requestedLat: lat, requestedLon: lon, distanceKm: distanceKm(grid, lat, lon, pixel.lat, pixel.lon) };
}

/**
 * The 27 km view of a GFS frame on the WRF grid: every WRF pixel takes the value of its nearest GFS cell.
 * Returns 70 x 35 values flat, index row * 35 + col with row 0 = south (the API's WRF orientation).
 */
export function gfsBlocksFor(grid: Grid, frame: GfsFrame, variable: GfsVariable): Float32Array {
  const field = frame[variable];
  const out = new Float32Array(WRF_ROWS * WRF_COLS);
  for (let i = 0; i < out.length; i++) {
    const g = grid.nearestGfsFlat[i];
    out[i] = field[Math.floor(g / GFS_COLS)][g % GFS_COLS];
  }
  return out;
}
