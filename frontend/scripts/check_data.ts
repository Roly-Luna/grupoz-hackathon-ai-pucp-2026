/**
 * Unit check of src/data against the API's own request example (run in node:22-alpine, no install needed):
 *   docker run --rm -v "$PWD":/app -w /app node:22-alpine node --experimental-strip-types scripts/check_data.ts
 */

import { readFileSync } from 'node:fs';
import { buildRequestForDay, buildRequestFromCube, createGfsCube, defaultTargetTimes, gfsBlocksFor, latLonToPixel,
  loadGrid, loadPlaces, pixelToLatLon } from '../src/data/index.ts';
import type { ForecastRequestBody, GfsMeta, GridJson } from '../src/data/index.ts';

const read = (p: string): Buffer => readFileSync(new URL(p, import.meta.url));
const fail = (msg: string): never => { throw new Error(msg); };

// Serve public/data through fetch, as the browser would.
globalThis.fetch = (async (input: string | URL) => {
  const file = String(input).replace(/^.*\/data\//, '');
  const bytes = read(`../public/data/${file}`);
  return new Response(new Uint8Array(bytes), { status: 200 });
}) as typeof fetch;

const meta = JSON.parse(read('../public/data/gfs_test.meta.json').toString()) as GfsMeta;
const bin = read('../public/data/gfs_test.bin');
const cube = createGfsCube(meta, bin.buffer.slice(bin.byteOffset, bin.byteOffset + bin.byteLength) as ArrayBuffer);
const example = JSON.parse(read('../../app_modelo/examples/request_example.json').toString()) as ForecastRequestBody;

const body = await buildRequestForDay('2024-07-10');
if (body.gfs.start_time !== example.gfs.start_time) fail(`start_time ${body.gfs.start_time} != ${example.gfs.start_time}`);
if (body.gfs.frames.length !== example.gfs.frames.length) fail('frame count differs');
let maxDiff = 0;
let values = 0;
for (let i = 0; i < body.gfs.frames.length; i++) {
  for (const k of ['rh', 't', 'u', 'v'] as const) {
    for (let r = 0; r < 17; r++) for (let c = 0; c < 13; c++) {
      maxDiff = Math.max(maxDiff, Math.abs(body.gfs.frames[i][k][r][c] - example.gfs.frames[i][k][r][c]));
      values++;
    }
  }
}
if (maxDiff > 0.01) fail(`max diff ${maxDiff}`);
if (Object.keys(body).join() !== 'gfs') fail(`unexpected keys ${Object.keys(body)}`);
console.log(`buildRequestForDay('2024-07-10'): start_time ${body.gfs.start_time}, ${body.gfs.frames.length} frames, ` +
  `${values} values, max |diff| vs request_example.json = ${maxDiff.toFixed(5)} (limit 0.01), ` +
  `${(JSON.stringify(body).length / 1e3).toFixed(0)} kB`);

// cube.get matches the frame accessor and the request (frame 0 = cube index 180).
const idx = cube.indexOf('2024-07-09T12:00:00Z');
if (idx !== meta.windows['2024-07-10'].startIndex) fail('indexOf');
if (Math.abs(cube.get(idx, 't', 0, 0) - example.gfs.frames[0].t[0][0]) > 1e-4) fail('cube.get');

// Scenario options.
const hot = buildRequestFromCube(cube, '2024-07-10', { dT: 2, rhMul: 1.5, windMul: 2, nightDT: -3,
  targets: ['2024-07-10T12:00:00.000Z'], mode: 'fast', clientReference: 'check' });
const t0 = hot.gfs.frames[0].t[0][0] - example.gfs.frames[0].t[0][0]; // 12 UTC = 07 local, day
const t12 = hot.gfs.frames[12].t[0][0] - example.gfs.frames[12].t[0][0]; // 00 UTC = 19 local, night
const maxRh = Math.max(...hot.gfs.frames.flatMap((f) => f.rh.flat()));
if (Math.abs(t0 - 2) > 0.011 || Math.abs(t12 + 1) > 0.011 || maxRh > 100) fail(`options ${t0} ${t12} ${maxRh}`);
if (hot.target_times?.[0] !== '2024-07-10T12:00:00Z' || hot.mode !== 'fast' || hot.client_reference !== 'check') fail('opts');
console.log(`options: dT +2 day frame ${t0.toFixed(2)} K, night frame ${t12.toFixed(2)} K, RH max ${maxRh}, ` +
  `target_times ${JSON.stringify(hot.target_times)}, mode ${hot.mode}`);
let threw = false;
try { buildRequestFromCube(cube, '2024-07-31'); } catch { threw = true; }
if (!threw) fail('invalid day accepted');
console.log(`defaultTargetTimes: ${defaultTargetTimes('2024-07-10').join(', ')}`);

// Grid helpers against the README sites table.
const grid = await loadGrid();
const places = await loadPlaces();
for (const p of places) {
  const px = latLonToPixel(grid, p.lat, p.lon) ?? fail(`${p.name} outside`);
  if (px.row !== p.row || px.col !== p.col || Math.abs(px.elevationM - p.elevationM) > 0.051 ||
    Math.abs(px.distanceKm - p.distanceKm) > 0.0011) fail(`${p.name}: ${JSON.stringify(px)}`);
}
const corner = latLonToPixel(grid, -10.2776, -78.0466);
const far = latLonToPixel(grid, -8.3897, -77.09);
if (corner?.row !== 0 || corner.col !== 0 || Math.abs(corner.distanceKm - 2.101) > 0.0011) fail('corner 0:0');
if (far?.row !== 69 || far.col !== 34 || Math.abs(far.distanceKm - 2.107) > 0.0011) fail('corner 69:34');
if (latLonToPixel(grid, -10.2777, -78.0) !== null || latLonToPixel(grid, -12.05, -77.04) !== null) fail('outside');
const huaraz = pixelToLatLon(grid, 27, 18);
console.log(`places: ${places.length} sites match latLonToPixel (row, col, elevation, distance); corners 0:0 at ` +
  `${corner.distanceKm.toFixed(3)} km and 69:34 at ${far.distanceKm.toFixed(3)} km, as the README; pixel 27:18 = ` +
  `${huaraz.lat}, ${huaraz.lon}, ${huaraz.elevationM} m`);

// gfsBlocksFor: the nearest-cell map really is the nearest cell.
const gj = JSON.parse(read('../public/data/grid.json').toString()) as GridJson;
const blocks = gfsBlocksFor(grid, cube.frame(idx), 't');
let blockErr = 0;
for (let r = 0; r < 70; r++) for (let c = 0; c < 35; c++) {
  const lat = gj.wrf.lats[r], lon = gj.wrf.lons[c];
  const gr = gj.gfs.lats.reduce((b, v, i, a) => (Math.abs(v - lat) < Math.abs(a[b] - lat) ? i : b), 0);
  const gc = gj.gfs.lons.reduce((b, v, i, a) => (Math.abs(v - lon) < Math.abs(a[b] - lon) ? i : b), 0);
  blockErr = Math.max(blockErr, Math.abs(blocks[r * 35 + c] - cube.get(idx, 't', gr, gc)));
}
if (blockErr > 0) fail(`blocks ${blockErr}`);
const distinct = new Set(grid.nearestGfsFlat).size;
console.log(`gfsBlocksFor: 2450 values match the nearest GFS cell; the WRF domain spans ${distinct} GFS cells`);
console.log('ALL CHECKS PASSED');
