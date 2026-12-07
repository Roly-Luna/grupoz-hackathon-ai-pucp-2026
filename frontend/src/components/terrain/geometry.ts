/**
 * Terrain geometry built once from the 70 x 35 DEM.
 *
 * Every WRF pixel is its own quad (4 vertices, 2 triangles) spanning the pixel footprint, so a colour can be either
 * per pixel (GFS 27 km blocks with crisp edges) or per shared corner (smooth IA 3 km field). Corner heights are the
 * mean of the surrounding pixels, so the surface is continuous; normals come from the corner height grid.
 *
 * Scene frame: local equirectangular metric frame centred on the domain, 1 scene unit = SCENE_KM km.
 * x = east, z = south (north = -z, away from the default camera), y = elevation in true scale (the mesh is scaled in y
 * by the vertical exaggeration). Face f belongs to pixel floor(f / 2).
 */

import { BufferAttribute, BufferGeometry } from 'three';
import { WRF_COLS, WRF_ROWS, type Grid } from '../../data/index.ts';

/** Kilometres per scene unit. */
export const SCENE_KM = 20;

export const PIXELS = WRF_ROWS * WRF_COLS;
export const VERTS = PIXELS * 4;
const CROWS = WRF_ROWS + 1;
const CCOLS = WRF_COLS + 1;

export interface TerrainFrame {
  lat0: number;
  lon0: number;
  kmLat: number;
  kmLon: number;
  /** Scene x of a longitude. */
  x(lon: number): number;
  /** Scene z of a latitude. */
  z(lat: number): number;
  /** Scene y (before exaggeration) of an elevation in metres. */
  y(m: number): number;
  /** Inverse of x / z. */
  lon(x: number): number;
  lat(z: number): number;
  /** Half extents of the domain in scene units. */
  halfWidth: number;
  halfDepth: number;
}

export interface TerrainGeometry {
  frame: TerrainFrame;
  /** Shared by the terrain mesh; colour attributes "color" (IA) and "colorB" (GFS) are updated in place. */
  geometry: BufferGeometry;
  /** Side walls of the diorama block, down to the base. */
  skirt: BufferGeometry;
  /** For each vertex, the corner index (row * 36 + col of the 71 x 36 corner grid). */
  vertexCorner: Int32Array;
  /** For each corner, up to 4 adjacent pixel indices (-1 when absent). */
  cornerPixels: Int32Array;
  /** Corner heights in metres. */
  cornerHeight: Float32Array;
  /** Pixel centre scene positions x, z (no y). */
  pixelX: Float32Array;
  pixelZ: Float32Array;
  /** Base y of the block (scene units, before exaggeration). */
  baseY: number;
}

function edges(centres: readonly number[]): Float64Array {
  const n = centres.length;
  const out = new Float64Array(n + 1);
  for (let i = 1; i < n; i++) out[i] = (centres[i - 1]! + centres[i]!) / 2;
  out[0] = centres[0]! - (centres[1]! - centres[0]!) / 2;
  out[n] = centres[n - 1]! + (centres[n - 1]! - centres[n - 2]!) / 2;
  return out;
}

export function createFrame(grid: Grid): TerrainFrame {
  const lats = grid.wrf.lats;
  const lons = grid.wrf.lons;
  const lat0 = (lats[0]! + lats[lats.length - 1]!) / 2;
  const lon0 = (lons[0]! + lons[lons.length - 1]!) / 2;
  const kmLat = grid.kmPerDegreeLat;
  const kmLon = grid.kmPerDegreeLonEquator * Math.cos((lat0 * Math.PI) / 180);
  const latE = edges(lats);
  const lonE = edges(lons);
  const frame: TerrainFrame = {
    lat0,
    lon0,
    kmLat,
    kmLon,
    x: (lon) => ((lon - lon0) * kmLon) / SCENE_KM,
    z: (lat) => (-(lat - lat0) * kmLat) / SCENE_KM,
    y: (m) => m / 1000 / SCENE_KM,
    lon: (x) => lon0 + (x * SCENE_KM) / kmLon,
    lat: (z) => lat0 - (z * SCENE_KM) / kmLat,
    halfWidth: 0,
    halfDepth: 0,
  };
  frame.halfWidth = Math.abs(frame.x(lonE[lonE.length - 1]!) - frame.x(lonE[0]!)) / 2;
  frame.halfDepth = Math.abs(frame.z(latE[latE.length - 1]!) - frame.z(latE[0]!)) / 2;
  return frame;
}

export function buildTerrain(grid: Grid): TerrainGeometry {
  const frame = createFrame(grid);
  const latE = edges(grid.wrf.lats);
  const lonE = edges(grid.wrf.lons);
  const dem = grid.demFlat;

  // Corner grid (71 x 36): heights and adjacent pixels.
  const cornerPixels = new Int32Array(CROWS * CCOLS * 4).fill(-1);
  const cornerHeight = new Float32Array(CROWS * CCOLS);
  for (let r = 0; r < CROWS; r++) {
    for (let c = 0; c < CCOLS; c++) {
      const k = r * CCOLS + c;
      let sum = 0;
      let n = 0;
      let slot = 0;
      for (let dr = -1; dr <= 0; dr++) {
        for (let dc = -1; dc <= 0; dc++) {
          const pr = r + dr;
          const pc = c + dc;
          if (pr < 0 || pr >= WRF_ROWS || pc < 0 || pc >= WRF_COLS) continue;
          const p = pr * WRF_COLS + pc;
          cornerPixels[k * 4 + slot++] = p;
          sum += dem[p]!;
          n++;
        }
      }
      cornerHeight[k] = n ? sum / n : 0;
    }
  }

  // Corner positions and normals (central differences on the corner grid, true vertical scale).
  const cx = new Float32Array(CCOLS);
  const cz = new Float32Array(CROWS);
  for (let c = 0; c < CCOLS; c++) cx[c] = frame.x(lonE[c]!);
  for (let r = 0; r < CROWS; r++) cz[r] = frame.z(latE[r]!);
  const cornerNormal = new Float32Array(CROWS * CCOLS * 3);
  for (let r = 0; r < CROWS; r++) {
    for (let c = 0; c < CCOLS; c++) {
      const c0 = Math.max(0, c - 1);
      const c1 = Math.min(CCOLS - 1, c + 1);
      const r0 = Math.max(0, r - 1);
      const r1 = Math.min(CROWS - 1, r + 1);
      const dhdx = (frame.y(cornerHeight[r * CCOLS + c1]!) - frame.y(cornerHeight[r * CCOLS + c0]!)) / (cx[c1]! - cx[c0]!);
      const dhdz = (frame.y(cornerHeight[r1 * CCOLS + c]!) - frame.y(cornerHeight[r0 * CCOLS + c]!)) / (cz[r1]! - cz[r0]!);
      const nx = -dhdx;
      const ny = 1;
      const nz = -dhdz;
      const len = Math.hypot(nx, ny, nz);
      const k = (r * CCOLS + c) * 3;
      cornerNormal[k] = nx / len;
      cornerNormal[k + 1] = ny / len;
      cornerNormal[k + 2] = nz / len;
    }
  }

  // One quad per pixel: v0 SW, v1 SE, v2 NW, v3 NE; triangles (v0, v1, v2) and (v1, v3, v2) face up.
  const positions = new Float32Array(VERTS * 3);
  const normals = new Float32Array(VERTS * 3);
  const vertexCorner = new Int32Array(VERTS);
  const index = new Uint32Array(PIXELS * 6);
  const pixelX = new Float32Array(PIXELS);
  const pixelZ = new Float32Array(PIXELS);
  for (let r = 0; r < WRF_ROWS; r++) {
    for (let c = 0; c < WRF_COLS; c++) {
      const p = r * WRF_COLS + c;
      pixelX[p] = frame.x(grid.wrf.lons[c]!);
      pixelZ[p] = frame.z(grid.wrf.lats[r]!);
      const corners = [r * CCOLS + c, r * CCOLS + c + 1, (r + 1) * CCOLS + c, (r + 1) * CCOLS + c + 1];
      for (let j = 0; j < 4; j++) {
        const k = corners[j]!;
        const v = p * 4 + j;
        const kr = Math.floor(k / CCOLS);
        const kc = k % CCOLS;
        vertexCorner[v] = k;
        positions[v * 3] = cx[kc]!;
        positions[v * 3 + 1] = frame.y(cornerHeight[k]!);
        positions[v * 3 + 2] = cz[kr]!;
        normals[v * 3] = cornerNormal[k * 3]!;
        normals[v * 3 + 1] = cornerNormal[k * 3 + 1]!;
        normals[v * 3 + 2] = cornerNormal[k * 3 + 2]!;
      }
      const b = p * 4;
      index.set([b, b + 1, b + 2, b + 1, b + 3, b + 2], p * 6);
    }
  }

  const geometry = new BufferGeometry();
  geometry.setIndex(new BufferAttribute(index, 1));
  geometry.setAttribute('position', new BufferAttribute(positions, 3));
  geometry.setAttribute('normal', new BufferAttribute(normals, 3));
  geometry.setAttribute('color', new BufferAttribute(new Float32Array(VERTS * 3), 3));
  geometry.setAttribute('colorB', new BufferAttribute(new Float32Array(VERTS * 3), 3));
  geometry.computeBoundingBox();
  geometry.computeBoundingSphere();

  // Skirt: a vertical wall along the four edges, from the surface down to baseY.
  const baseY = frame.y(-1200);
  const ring: number[] = []; // corner indices around the border, closed loop
  for (let c = 0; c < CCOLS; c++) ring.push(c); // south edge, west -> east
  for (let r = 1; r < CROWS; r++) ring.push(r * CCOLS + CCOLS - 1); // east edge, south -> north
  for (let c = CCOLS - 2; c >= 0; c--) ring.push((CROWS - 1) * CCOLS + c); // north edge, east -> west
  for (let r = CROWS - 2; r >= 0; r--) ring.push(r * CCOLS); // west edge, north -> south
  const sPos = new Float32Array(ring.length * 2 * 3);
  const sIdx: number[] = [];
  ring.forEach((k, i) => {
    const kr = Math.floor(k / CCOLS);
    const kc = k % CCOLS;
    const x = cx[kc]!;
    const z = cz[kr]!;
    sPos.set([x, frame.y(cornerHeight[k]!), z, x, baseY, z], i * 6);
    if (i > 0) {
      const a = (i - 1) * 2;
      const b = i * 2;
      sIdx.push(a, a + 1, b, b, a + 1, b + 1);
    }
  });
  const skirt = new BufferGeometry();
  skirt.setIndex(sIdx);
  skirt.setAttribute('position', new BufferAttribute(sPos, 3));
  skirt.computeVertexNormals();

  return { frame, geometry, skirt, vertexCorner, cornerPixels, cornerHeight, pixelX, pixelZ, baseY };
}

/**
 * Fills a per-vertex colour buffer. `perPixel` = every vertex of a pixel quad takes the pixel colour (blocky GFS);
 * otherwise each vertex takes the mean of the finite values of the pixels around its corner (smooth).
 */
export function fillVertexColors(
  terrain: TerrainGeometry,
  values: ArrayLike<number>,
  perPixel: boolean,
  write: (value: number, out: Float32Array, offset: number) => void,
  out: Float32Array,
  cornerScratch: Float32Array,
): void {
  if (perPixel) {
    const tmp = new Float32Array(3);
    for (let p = 0; p < PIXELS; p++) {
      write(values[p]!, tmp, 0);
      for (let j = 0; j < 4; j++) out.set(tmp, (p * 4 + j) * 3);
    }
    return;
  }
  const { cornerPixels, vertexCorner } = terrain;
  const nCorners = cornerPixels.length / 4;
  for (let k = 0; k < nCorners; k++) {
    let sum = 0;
    let n = 0;
    for (let s = 0; s < 4; s++) {
      const p = cornerPixels[k * 4 + s]!;
      if (p < 0) continue;
      const v = values[p]!;
      if (Number.isFinite(v)) {
        sum += v;
        n++;
      }
    }
    write(n ? sum / n : Number.NaN, cornerScratch, k * 3);
  }
  for (let v = 0; v < VERTS; v++) {
    const k = vertexCorner[v]! * 3;
    out[v * 3] = cornerScratch[k]!;
    out[v * 3 + 1] = cornerScratch[k + 1]!;
    out[v * 3 + 2] = cornerScratch[k + 2]!;
  }
}

/** Corner-grid size, for scratch buffers. */
export const CORNERS = CROWS * CCOLS;
