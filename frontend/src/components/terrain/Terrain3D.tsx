/**
 * 3D terrain hero: the 70 x 35 DEM extruded with vertical exaggeration and coloured by a field (IA 3 km), by the GFS
 * input as 27 km blocks, or by both with a screen-space swipe. Before the first forecast it shows the elevation.
 *
 * Geometry is built once per grid; only the colour attributes change, with a ~300 ms cross-fade between hours.
 * Key place labels are plain DOM over the canvas, positioned every frame from their 3D anchors, and a label that
 * would overlap a higher-priority one is hidden.
 */

import {
  Component,
  Suspense,
  useCallback,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  type ErrorInfo,
  type KeyboardEvent as ReactKeyboardEvent,
  type PointerEvent as ReactPointerEvent,
  type ReactNode,
  type RefObject,
} from 'react';
import { Canvas, useFrame, useThree, type ThreeEvent } from '@react-three/fiber';
import { Html, OrbitControls } from '@react-three/drei';
import {
  Color,
  ConeGeometry,
  DoubleSide,
  InstancedMesh,
  Mesh,
  MeshStandardMaterial,
  Object3D,
  PerspectiveCamera,
  Vector3,
  type BufferAttribute,
} from 'three';
import { WRF_COLS, WRF_ROWS, type Grid, type Place } from '../../data/index.ts';
import {
  CORNERS,
  PIXELS,
  VERTS,
  buildTerrain,
  fillVertexColors,
  type TerrainGeometry,
} from './geometry.ts';
import { hasWebGL, usePrefersReducedMotion } from './hooks.ts';
import Legend from './Legend.tsx';
import {
  VARIABLE_SHORT,
  formatValue,
  writeLinearColor,
  type TerrainColorKey,
  type TerrainVariable,
} from './terrainColors.ts';
import styles from './Terrain3D.module.css';

export type TerrainView = 'ia' | 'gfs' | 'split';

/** What is under the pointer (or was picked): pixel centre, its elevation and the values shown. */
export interface TerrainHoverInfo {
  row: number;
  col: number;
  lat: number;
  lon: number;
  elevationM: number;
  /** IA 3 km value in display units (null when no field). */
  value: number | null;
  /** GFS 27 km value in display units (null when no gfsField). */
  gfsValue: number | null;
}

export interface Terrain3DProps {
  grid: Grid;
  /**
   * IA 3 km values for the colour: 70 x 35 flat (index row * 35 + col, row 0 = south), display units
   * (T in degC, RH in %, wind speed in m/s, frost probability in %). Null = empty state, coloured by elevation.
   */
  field: Float32Array | null;
  variable: TerrainVariable;
  /** GFS input at the same hour on the WRF grid (nearest GFS cell per pixel), same layout and units as `field`. */
  gfsField?: Float32Array | null;
  view: TerrainView;
  /** Vertical exaggeration, 1 = true scale (see EXAGGERATION_RANGE). */
  exaggeration: number;
  /** U and V (m/s, 70 x 35 flat like `field`) for the wind arrows; null hides them. */
  wind?: { u: Float32Array; v: Float32Array } | null;
  places: Place[];
  selectedPoint: { lat: number; lon: number } | null;
  /** Click on the terrain or on a place label (pixel centre for the terrain, the site coordinates for a label). */
  onPick: (lat: number, lon: number) => void;
  onHover?: (info: TerrainHoverInfo | null) => void;
  /** Colour legend in the lower-left corner (default true). */
  showLegend?: boolean;
  /** Extra overlay content over the canvas (e.g. status pills). */
  children?: ReactNode;
  className?: string;
}

export const EXAGGERATION_RANGE = { min: 1, max: 6, step: 0.5, default: 3 } as const;

const FADE_MS = 300;
/** Fog tint: the dusk violet of the sky drawn in CSS behind the (transparent) canvas. */
const BG = '#0f1d3a';
const ACCENT = '#6aaeff';

// ------------------------------------------------------------------------------------------------ material

interface SplitUniforms {
  uSplit: { value: number };
}

/** MeshStandardMaterial with a second vertex colour (colorB) used left of the screen-space x = uSplit (px). */
function createTerrainMaterial(uniforms: SplitUniforms): MeshStandardMaterial {
  const material = new MeshStandardMaterial({ vertexColors: true, roughness: 0.93, metalness: 0 });
  material.onBeforeCompile = (shader) => {
    shader.uniforms.uSplit = uniforms.uSplit;
    shader.vertexShader = `attribute vec3 colorB;\nvarying vec3 vColorB;\n${shader.vertexShader}`.replace(
      '#include <color_vertex>',
      '#include <color_vertex>\n  vColorB = colorB;',
    );
    shader.fragmentShader = `uniform float uSplit;\nvarying vec3 vColorB;\n${shader.fragmentShader}`.replace(
      '#include <color_fragment>',
      'diffuseColor.rgb *= (gl_FragCoord.x < uSplit ? vColorB : vColor.rgb);',
    );
  };
  material.customProgramCacheKey = () => 'andes-terrain-split-v1';
  return material;
}

// ------------------------------------------------------------------------------------------------ colours

interface ColorSpec {
  key: TerrainColorKey;
  values: ArrayLike<number>;
  perPixel: boolean;
}

/** Cross-fades a colour attribute towards `target` over FADE_MS (instantly when reduced motion). */
function useColorFade(attr: BufferAttribute, target: Float32Array, instant: boolean) {
  const from = useRef(new Float32Array(VERTS * 3));
  const start = useRef<number | null>(null);
  const first = useRef(true);

  useLayoutEffect(() => {
    const cur = attr.array as Float32Array;
    if (instant || first.current) {
      cur.set(target);
      attr.needsUpdate = true;
      start.current = null;
      first.current = false;
      return;
    }
    from.current.set(cur);
    start.current = performance.now();
  }, [attr, target, instant]);

  useFrame(() => {
    if (start.current === null) return;
    const t = Math.min(1, (performance.now() - start.current) / FADE_MS);
    const e = t * (2 - t); // ease-out
    const cur = attr.array as Float32Array;
    const a = from.current;
    for (let i = 0; i < cur.length; i++) cur[i] = a[i]! + (target[i]! - a[i]!) * e;
    attr.needsUpdate = true;
    if (t >= 1) start.current = null;
  });
}

function useTargetColors(terrain: TerrainGeometry, spec: ColorSpec): Float32Array {
  return useMemo(() => {
    const out = new Float32Array(VERTS * 3);
    const scratch = new Float32Array(CORNERS * 3);
    fillVertexColors(
      terrain,
      spec.values,
      spec.perPixel,
      (v, buf, o) => writeLinearColor(spec.key, v, buf, o),
      out,
      scratch,
    );
    return out;
  }, [terrain, spec.key, spec.values, spec.perPixel]);
}

// ------------------------------------------------------------------------------------------------ scene parts

interface TerrainMeshProps {
  terrain: TerrainGeometry;
  colorA: ColorSpec;
  colorB: ColorSpec;
  /** Fraction of the canvas width (0..1) left of which colour B is drawn. */
  splitFraction: number;
  exaggeration: number;
  instant: boolean;
  onHoverPixel: (pixel: number | null) => void;
  onClickPixel: (pixel: number) => void;
}

function TerrainMesh({
  terrain,
  colorA,
  colorB,
  splitFraction,
  exaggeration,
  instant,
  onHoverPixel,
  onClickPixel,
}: TerrainMeshProps) {
  const uniforms = useMemo<SplitUniforms>(() => ({ uSplit: { value: -1 } }), []);
  const material = useMemo(() => createTerrainMaterial(uniforms), [uniforms]);
  useEffect(() => () => material.dispose(), [material]);

  const targetA = useTargetColors(terrain, colorA);
  const targetB = useTargetColors(terrain, colorB);
  useColorFade(terrain.geometry.getAttribute('color') as BufferAttribute, targetA, instant);
  useColorFade(terrain.geometry.getAttribute('colorB') as BufferAttribute, targetB, instant);

  useFrame((state) => {
    const width = state.gl.domElement.width; // drawing-buffer pixels, like gl_FragCoord
    uniforms.uSplit.value = splitFraction <= 0 ? -1 : splitFraction >= 1 ? width + 1 : splitFraction * width;
  });

  const lastPixel = useRef<number | null>(null);
  const pixelOf = (e: ThreeEvent<PointerEvent | MouseEvent>): number | null =>
    e.faceIndex == null ? null : Math.floor(e.faceIndex / 2);

  return (
    <group scale={[1, exaggeration, 1]}>
      <mesh
        geometry={terrain.geometry}
        material={material}
        onPointerMove={(e) => {
          e.stopPropagation();
          const p = pixelOf(e);
          if (p !== lastPixel.current) {
            lastPixel.current = p;
            onHoverPixel(p);
          }
        }}
        onPointerOut={() => {
          lastPixel.current = null;
          onHoverPixel(null);
        }}
        onClick={(e) => {
          if (e.delta > 6) return; // a drag, not a click
          e.stopPropagation();
          const p = pixelOf(e);
          if (p !== null) onClickPixel(p);
        }}
      />
      <mesh geometry={terrain.skirt} raycast={() => null}>
        <meshStandardMaterial color="#1b2840" roughness={1} side={DoubleSide} />
      </mesh>
    </group>
  );
}

function surfaceY(terrain: TerrainGeometry, grid: Grid, pixel: number, exaggeration: number): number {
  return terrain.frame.y(grid.demFlat[pixel] ?? 0) * exaggeration;
}

function nearestIndex(axis: readonly number[], value: number): number {
  let best = 0;
  let bestDist = Infinity;
  for (let i = 0; i < axis.length; i++) {
    const d = Math.abs(axis[i]! - value);
    if (d < bestDist) {
      best = i;
      bestDist = d;
    }
  }
  return best;
}

function pixelOfLatLon(grid: Grid, lat: number, lon: number): number {
  return nearestIndex(grid.wrf.lats, lat) * WRF_COLS + nearestIndex(grid.wrf.lons, lon);
}

/** The only places labelled on the terrain, in priority order (a label hides when it overlaps an earlier one). */
const KEY_PLACES: ReadonlyArray<{ match: RegExp; label: string }> = [
  { match: /^Huaraz/, label: 'Huaraz' },
  { match: /^Huascarán/, label: 'Huascarán' },
  { match: /^Caraz/, label: 'Caraz' },
  { match: /^Yungay/, label: 'Yungay' },
  { match: /^Carhuaz/, label: 'Carhuaz' },
  { match: /^Recuay/, label: 'Recuay' },
  { match: /^Glaciar Pastoruri/, label: 'Pastoruri' },
];

interface KeyPlace {
  place: Place;
  label: string;
}

function keyPlacesOf(places: Place[]): KeyPlace[] {
  const out: KeyPlace[] = [];
  for (const k of KEY_PLACES) {
    const place = places.find((p) => k.match.test(p.name));
    if (place) out.push({ place, label: k.label });
  }
  return out;
}

const PIN_H = 0.22;
const LABEL_GAP = 4;

/** Stems and dots of the key places, plus the per-frame projection of their DOM labels with collision hiding. */
function KeyPlaceMarkers({
  terrain,
  grid,
  items,
  exaggeration,
  layer,
}: {
  terrain: TerrainGeometry;
  grid: Grid;
  items: KeyPlace[];
  exaggeration: number;
  layer: RefObject<HTMLDivElement>;
}) {
  const anchors = useMemo(
    () =>
      items.map(({ place }) => {
        const p = place.row * WRF_COLS + place.col;
        return new Vector3(terrain.frame.x(place.lon), surfaceY(terrain, grid, p, exaggeration) + PIN_H, terrain.frame.z(place.lat));
      }),
    [items, terrain, grid, exaggeration],
  );
  const scratch = useMemo(() => new Vector3(), []);
  const widths = useRef<number[]>([]);
  const last = useRef<string[]>([]);
  const pins = useRef<Array<Object3D | null>>([]);

  useFrame(({ camera, size }) => {
    const root = layer.current;
    if (!root) return;
    const els = root.children;
    const placed: Array<[number, number, number, number]> = [];
    for (let i = 0; i < anchors.length; i++) {
      const el = els[i] as HTMLElement | undefined;
      if (!el) continue;
      let w = widths.current[i];
      if (!w) {
        w = el.offsetWidth;
        if (w) widths.current[i] = w;
      }
      const h = 20;
      scratch.copy(anchors[i]!).project(camera);
      const sx = ((scratch.x + 1) / 2) * size.width;
      const sy = ((1 - scratch.y) / 2) * size.height;
      const x0 = sx - (w ?? 0) / 2;
      const y0 = sy - h - 4;
      let visible = scratch.z < 1 && x0 >= 2 && x0 + (w ?? 0) <= size.width - 2 && y0 >= 2 && sy < size.height;
      if (visible) {
        for (const [ax, ay, aw, ah] of placed) {
          if (x0 < ax + aw + LABEL_GAP && x0 + (w ?? 0) + LABEL_GAP > ax && y0 < ay + ah + 2 && y0 + h + 2 > ay) {
            visible = false;
            break;
          }
        }
      }
      if (visible) placed.push([x0, y0, w ?? 0, h]);
      const pin = pins.current[i];
      if (pin) pin.visible = visible;
      const style = visible ? `translate(${x0.toFixed(1)}px, ${y0.toFixed(1)}px)` : 'hidden';
      if (last.current[i] !== style) {
        last.current[i] = style;
        if (visible) {
          el.style.transform = style;
          el.style.visibility = 'visible';
        } else {
          el.style.visibility = 'hidden';
        }
      }
    }
  });

  return (
    <group>
      {anchors.map((a, i) => (
        <group
          key={items[i]!.label}
          ref={(el) => {
            pins.current[i] = el;
          }}
          position={[a.x, a.y - PIN_H, a.z]}
        >
          <mesh position={[0, PIN_H / 2, 0]} raycast={() => null}>
            <cylinderGeometry args={[0.006, 0.006, PIN_H, 6]} />
            <meshBasicMaterial color="#e8eef8" transparent opacity={0.55} />
          </mesh>
          <mesh position={[0, PIN_H, 0]} raycast={() => null}>
            <sphereGeometry args={[0.022, 12, 12]} />
            <meshBasicMaterial color="#e8eef8" />
          </mesh>
        </group>
      ))}
    </group>
  );
}

function SelectedMarker({
  terrain,
  grid,
  point,
  exaggeration,
  animate,
}: {
  terrain: TerrainGeometry;
  grid: Grid;
  point: { lat: number; lon: number };
  exaggeration: number;
  animate: boolean;
}) {
  const cone = useRef<Mesh>(null);
  const p = pixelOfLatLon(grid, point.lat, point.lon);
  const x = terrain.frame.x(point.lon);
  const z = terrain.frame.z(point.lat);
  const y = surfaceY(terrain, grid, p, exaggeration);
  useFrame((state) => {
    if (!cone.current) return;
    cone.current.position.y = 0.26 + (animate ? Math.sin(state.clock.elapsedTime * 2.2) * 0.03 : 0);
  });
  return (
    <group position={[x, y, z]}>
      <mesh rotation={[-Math.PI / 2, 0, 0]} position={[0, 0.01, 0]} raycast={() => null}>
        <ringGeometry args={[0.07, 0.1, 32]} />
        <meshBasicMaterial color={ACCENT} transparent opacity={0.9} side={DoubleSide} depthTest={false} />
      </mesh>
      <mesh ref={cone} rotation={[Math.PI, 0, 0]} position={[0, 0.26, 0]} raycast={() => null}>
        <coneGeometry args={[0.06, 0.18, 16]} />
        <meshStandardMaterial color={ACCENT} emissive={ACCENT} emissiveIntensity={0.45} />
      </mesh>
    </group>
  );
}

const ARROW_STEP = 3;

function WindArrows({
  terrain,
  grid,
  wind,
  exaggeration,
}: {
  terrain: TerrainGeometry;
  grid: Grid;
  wind: { u: Float32Array; v: Float32Array };
  exaggeration: number;
}) {
  const pixels = useMemo(() => {
    const out: number[] = [];
    for (let r = 1; r < WRF_ROWS; r += ARROW_STEP) for (let c = 1; c < WRF_COLS; c += ARROW_STEP) out.push(r * WRF_COLS + c);
    return out;
  }, []);
  const geometry = useMemo(() => {
    const g = new ConeGeometry(0.035, 0.22, 8);
    g.rotateZ(-Math.PI / 2); // point along +x (east)
    return g;
  }, []);
  useEffect(() => () => geometry.dispose(), [geometry]);
  const mesh = useRef<InstancedMesh>(null);

  useLayoutEffect(() => {
    const m = mesh.current;
    if (!m) return;
    const dummy = new Object3D();
    pixels.forEach((p, i) => {
      const u = wind.u[p] ?? 0;
      const v = wind.v[p] ?? 0;
      const speed = Math.hypot(u, v);
      const finite = Number.isFinite(speed);
      dummy.position.set(terrain.pixelX[p]!, surfaceY(terrain, grid, p, exaggeration) + 0.07, terrain.pixelZ[p]!);
      dummy.rotation.set(0, finite ? Math.atan2(v, u) : 0, 0); // +x rotated by atan2(v, u) about y points to (u, -v) = east/north
      const s = finite ? 0.5 + (Math.min(speed, 15) / 15) * 1.5 : 0;
      dummy.scale.set(s, 1, 1);
      dummy.updateMatrix();
      m.setMatrixAt(i, dummy.matrix);
    });
    m.instanceMatrix.needsUpdate = true;
  }, [pixels, wind, terrain, grid, exaggeration]);

  return (
    <instancedMesh ref={mesh} args={[geometry, undefined, pixels.length]} raycast={() => null}>
      <meshBasicMaterial color="#f2f6fb" transparent opacity={0.85} />
    </instancedMesh>
  );
}

function HoverTooltip({
  terrain,
  grid,
  info,
  variable,
  hasField,
  showIa,
  showGfs,
  exaggeration,
}: {
  terrain: TerrainGeometry;
  grid: Grid;
  info: TerrainHoverInfo;
  variable: TerrainVariable;
  hasField: boolean;
  showIa: boolean;
  showGfs: boolean;
  exaggeration: number;
}) {
  const p = info.row * WRF_COLS + info.col;
  const y = surfaceY(terrain, grid, p, exaggeration);
  return (
    <Html
      position={[terrain.pixelX[p]!, y, terrain.pixelZ[p]!]}
      zIndexRange={[40, 30]}
      className={styles.tooltipAnchor}
      style={{ pointerEvents: 'none' }}
    >
      <div className={styles.tooltip} role="status">
        {hasField && showIa && info.value !== null && (
          <div className={styles.tooltipRow}>
            <span>IA 3 km</span>
            <strong className="tabular">{formatValue(variable, info.value)}</strong>
          </div>
        )}
        {showGfs && info.gfsValue !== null && (
          <div className={styles.tooltipRow}>
            <span>GFS 27 km</span>
            <strong className="tabular">{formatValue(variable, info.gfsValue)}</strong>
          </div>
        )}
        <div className={styles.tooltipRow}>
          <span>{VARIABLE_SHORT.elevation}</span>
          <span className="tabular">{formatValue('elevation', info.elevationM)}</span>
        </div>
      </div>
    </Html>
  );
}

// ------------------------------------------------------------------------------------------------ scene

interface SceneProps extends Terrain3DProps {
  terrain: TerrainGeometry;
  splitFraction: number;
  reducedMotion: boolean;
  keyPlaces: KeyPlace[];
  labelLayer: RefObject<HTMLDivElement>;
}

function Scene(props: SceneProps) {
  const {
    grid,
    terrain,
    field,
    variable,
    gfsField,
    view,
    exaggeration,
    wind,
    selectedPoint,
    onPick,
    onHover,
    splitFraction,
    reducedMotion,
    keyPlaces,
    labelLayer,
  } = props;

  const [interacted, setInteracted] = useState(false);
  const [hover, setHover] = useState<TerrainHoverInfo | null>(null);

  const elevation: ColorSpec = useMemo(
    () => ({ key: 'elevation', values: grid.demFlat, perPixel: false }),
    [grid],
  );
  const colorA: ColorSpec = useMemo(
    () => (field ? { key: variable, values: field, perPixel: false } : elevation),
    [field, variable, elevation],
  );
  const colorB: ColorSpec = useMemo(
    () => (gfsField ? { key: variable, values: gfsField, perPixel: true } : colorA),
    [gfsField, variable, colorA],
  );

  const effectiveSplit = view === 'ia' ? 0 : view === 'gfs' ? 1 : splitFraction;

  const infoFor = useCallback(
    (p: number): TerrainHoverInfo => {
      const row = Math.floor(p / WRF_COLS);
      const col = p % WRF_COLS;
      const value = field ? field[p] ?? null : null;
      const gfsValue = gfsField ? gfsField[p] ?? null : null;
      return {
        row,
        col,
        lat: grid.wrf.lats[row]!,
        lon: grid.wrf.lons[col]!,
        elevationM: grid.demFlat[p] ?? 0,
        value: value !== null && Number.isFinite(value) ? value : null,
        gfsValue: gfsValue !== null && Number.isFinite(gfsValue) ? gfsValue : null,
      };
    },
    [field, gfsField, grid],
  );

  const hoverPixel = useRef<number | null>(null);
  const onHoverPixel = useCallback(
    (p: number | null) => {
      hoverPixel.current = p;
      const info = p === null || p < 0 || p >= PIXELS ? null : infoFor(p);
      setHover(info);
      onHover?.(info);
    },
    [infoFor, onHover],
  );
  // Refresh the tooltip values when the hour or variable changes under a still pointer.
  useEffect(() => {
    if (hoverPixel.current !== null) setHover(infoFor(hoverPixel.current));
  }, [infoFor]);

  const onClickPixel = useCallback(
    (p: number) => {
      const row = Math.floor(p / WRF_COLS);
      const col = p % WRF_COLS;
      onPick(grid.wrf.lats[row]!, grid.wrf.lons[col]!);
    },
    [grid, onPick],
  );

  return (
    <>
      <fog attach="fog" args={[BG, 18, 42]} />
      <hemisphereLight args={['#dcecff', '#1b2440', 1.15]} />
      <directionalLight position={[-6, 9, -4]} intensity={1.55} color="#fff6e8" />
      <directionalLight position={[5, 4, 8]} intensity={0.25} color="#9fd8ff" />

      <TerrainMesh
        terrain={terrain}
        colorA={colorA}
        colorB={colorB}
        splitFraction={effectiveSplit}
        exaggeration={exaggeration}
        instant={reducedMotion}
        onHoverPixel={onHoverPixel}
        onClickPixel={onClickPixel}
      />

      {wind && <WindArrows terrain={terrain} grid={grid} wind={wind} exaggeration={exaggeration} />}
      <KeyPlaceMarkers terrain={terrain} grid={grid} items={keyPlaces} exaggeration={exaggeration} layer={labelLayer} />
      {selectedPoint && (
        <SelectedMarker
          terrain={terrain}
          grid={grid}
          point={selectedPoint}
          exaggeration={exaggeration}
          animate={!reducedMotion}
        />
      )}
      {hover && (
        <HoverTooltip
          terrain={terrain}
          grid={grid}
          info={hover}
          variable={variable}
          hasField={!!field}
          showIa={view !== 'gfs'}
          showGfs={view !== 'ia'}
          exaggeration={exaggeration}
        />
      )}

      <CameraRig terrain={terrain} grid={grid} exaggeration={exaggeration} active={!interacted} sway={!reducedMotion} />
      <OrbitControls
        makeDefault
        enableDamping
        dampingFactor={0.08}
        target={[CAMERA_TARGET.x, CAMERA_TARGET.y, CAMERA_TARGET.z]}
        minDistance={3.5}
        maxDistance={40}
        maxPolarAngle={1.4}
        onStart={() => setInteracted(true)}
      />
    </>
  );
}

// ------------------------------------------------------------------------------------------------ camera rig

const CAMERA_TARGET = new Vector3(0, -0.45, 0.3);
const CAMERA_FOV = 38;
/** Default view direction: from the south-east, looking north along the long axis of the domain. */
const BASE_AZIMUTH = Math.atan2(4.0, 8.3);
const BASE_POLAR = 0.99;
/** Idle sway (radians either side of the default azimuth) and its angular speed. */
const SWAY = 0.3;
const SWAY_SPEED = 0.12;
/** Largest |NDC| any corner of the block may reach once fitted (leaves room for the labels). */
const FIT_MARGIN = 0.9;

function directionOf(azimuth: number, polar: number): Vector3 {
  return new Vector3(Math.sin(polar) * Math.sin(azimuth), Math.cos(polar), Math.sin(polar) * Math.cos(azimuth));
}

/** Smallest camera distance at which every corner of the block fits inside the view, for all sway angles. */
function fitDistance(terrain: TerrainGeometry, grid: Grid, exaggeration: number, aspect: number): number {
  const { halfWidth, halfDepth } = terrain.frame;
  const top = terrain.frame.y(grid.wrf.elevationRangeM[1]) * exaggeration;
  const bottom = terrain.baseY * exaggeration;
  const corners: Vector3[] = [];
  for (const x of [-halfWidth, halfWidth]) for (const z of [-halfDepth, halfDepth]) for (const y of [bottom, top]) corners.push(new Vector3(x, y, z));
  const cam = new PerspectiveCamera(CAMERA_FOV, aspect, 0.1, 200);
  const p = new Vector3();
  const fits = (dir: Vector3, d: number) => {
    cam.position.copy(CAMERA_TARGET).addScaledVector(dir, d);
    cam.lookAt(CAMERA_TARGET);
    cam.updateMatrixWorld();
    cam.updateProjectionMatrix();
    return corners.every((c) => {
      p.copy(c).project(cam);
      return p.z < 1 && Math.abs(p.x) <= FIT_MARGIN && Math.abs(p.y) <= FIT_MARGIN;
    });
  };
  let worst = 0;
  for (const az of [BASE_AZIMUTH - SWAY, BASE_AZIMUTH, BASE_AZIMUTH + SWAY]) {
    const dir = directionOf(az, BASE_POLAR);
    let lo = 2;
    let hi = 60;
    for (let i = 0; i < 24; i++) {
      const mid = (lo + hi) / 2;
      if (fits(dir, mid)) hi = mid;
      else lo = mid;
    }
    worst = Math.max(worst, hi);
  }
  return worst;
}

/**
 * Until the user drags the view, keeps the whole block framed for the current canvas size and sways the camera
 * gently around the default angle (a full turn would swing the long domain out of the frame).
 */
function CameraRig({
  terrain,
  grid,
  exaggeration,
  active,
  sway,
}: {
  terrain: TerrainGeometry;
  grid: Grid;
  exaggeration: number;
  active: boolean;
  sway: boolean;
}) {
  const size = useThree((st) => st.size);
  const distance = useMemo(
    () => fitDistance(terrain, grid, exaggeration, size.width / Math.max(1, size.height)),
    [terrain, grid, exaggeration, size.width, size.height],
  );
  const start = useRef<number | null>(null);
  useFrame(({ camera, clock }) => {
    if (!active) return;
    if (start.current === null) start.current = clock.elapsedTime;
    const t = clock.elapsedTime - start.current;
    const azimuth = BASE_AZIMUTH + (sway ? SWAY * Math.sin(t * SWAY_SPEED) : 0);
    camera.position.copy(CAMERA_TARGET).addScaledVector(directionOf(azimuth, BASE_POLAR), distance);
    camera.lookAt(CAMERA_TARGET);
  });
  return null;
}

// ------------------------------------------------------------------------------------------------ error boundary

class CanvasBoundary extends Component<{ fallback: ReactNode; children: ReactNode }, { failed: boolean }> {
  override state = { failed: false };

  static getDerivedStateFromError(): { failed: boolean } {
    return { failed: true };
  }

  override componentDidCatch(error: Error, info: ErrorInfo): void {
    console.error('Terrain3D failed to render', error, info.componentStack);
  }

  override render(): ReactNode {
    return this.state.failed ? this.props.fallback : this.props.children;
  }
}

// ------------------------------------------------------------------------------------------------ split divider

function SplitDivider({ fraction, onChange }: { fraction: number; onChange: (f: number) => void }) {
  const dragging = useRef(false);
  const ref = useRef<HTMLDivElement>(null);

  const update = (clientX: number) => {
    const parent = ref.current?.parentElement;
    if (!parent) return;
    const rect = parent.getBoundingClientRect();
    onChange(Math.min(0.97, Math.max(0.03, (clientX - rect.left) / rect.width)));
  };

  const onKey = (e: ReactKeyboardEvent<HTMLDivElement>) => {
    const step = e.shiftKey ? 0.1 : 0.02;
    if (e.key === 'ArrowLeft') onChange(Math.max(0.03, fraction - step));
    else if (e.key === 'ArrowRight') onChange(Math.min(0.97, fraction + step));
    else if (e.key === 'Home') onChange(0.03);
    else if (e.key === 'End') onChange(0.97);
    else return;
    e.preventDefault();
  };

  return (
    <div
      ref={ref}
      className={styles.divider}
      style={{ left: `${fraction * 100}%` }}
      role="slider"
      tabIndex={0}
      aria-label="Cortina GFS 27 km / IA 3 km"
      aria-valuemin={0}
      aria-valuemax={100}
      aria-valuenow={Math.round(fraction * 100)}
      aria-valuetext={`${Math.round(fraction * 100)} % GFS a la izquierda`}
      onKeyDown={onKey}
      onPointerDown={(e: ReactPointerEvent<HTMLDivElement>) => {
        dragging.current = true;
        e.currentTarget.setPointerCapture(e.pointerId);
        e.preventDefault();
      }}
      onPointerMove={(e) => dragging.current && update(e.clientX)}
      onPointerUp={(e) => {
        dragging.current = false;
        e.currentTarget.releasePointerCapture(e.pointerId);
      }}
    >
      <span className={styles.dividerLine} aria-hidden="true" />
      <span className={styles.dividerHandle} aria-hidden="true">
        ⟨ ⟩
      </span>
    </div>
  );
}

// ------------------------------------------------------------------------------------------------ main

function Fallback({ message }: { message: string }) {
  return (
    <div className={styles.fallback} role="alert">
      <strong>Vista 3D no disponible</strong>
      <span>{message}</span>
    </div>
  );
}

export default function Terrain3D(props: Terrain3DProps) {
  const { grid, field, gfsField, view, variable, places, onPick, showLegend = true, children, className } = props;
  const reducedMotion = usePrefersReducedMotion();
  const [webgl] = useState(hasWebGL);
  const [splitFraction, setSplitFraction] = useState(0.5);
  const labelLayer = useRef<HTMLDivElement>(null);
  const keyPlaces = useMemo(() => keyPlacesOf(places), [places]);

  const terrain = useMemo(() => buildTerrain(grid), [grid]);
  useEffect(
    () => () => {
      terrain.geometry.dispose();
      terrain.skirt.dispose();
    },
    [terrain],
  );

  const legendKey: TerrainColorKey = field || gfsField ? variable : 'elevation';
  const rootClass = [styles.root, className].filter(Boolean).join(' ');
  const fallback = <Fallback message="Tu navegador no pudo iniciar WebGL." />;

  return (
    <div className={rootClass}>
      {webgl ? (
        <CanvasBoundary fallback={fallback}>
          <Canvas
            className={styles.canvas}
            flat
            dpr={[1, 2]}
            camera={{ position: [4.0, 5.6, 8.6], fov: CAMERA_FOV, near: 0.1, far: 120 }}
            gl={{ antialias: true, alpha: true, powerPreference: 'high-performance' }}
            aria-label="Terreno 3D de la Cordillera Blanca (70 x 35 píxeles de 3 km). Arrastra para girar, clic para elegir un punto."
            role="img"
            onCreated={({ gl }) => {
              gl.setClearColor(new Color(BG), 0);
            }}
          >
            <Suspense fallback={null}>
              <Scene
                {...props}
                terrain={terrain}
                splitFraction={splitFraction}
                reducedMotion={reducedMotion}
                keyPlaces={keyPlaces}
                labelLayer={labelLayer}
              />
            </Suspense>
          </Canvas>
        </CanvasBoundary>
      ) : (
        fallback
      )}

      {webgl && (
        <>
          <div ref={labelLayer} className={styles.labels}>
            {keyPlaces.map(({ place, label }) => (
              <button
                key={label}
                type="button"
                className={styles.placeLabel}
                style={{ visibility: 'hidden' }}
                onClick={() => onPick(place.lat, place.lon)}
                aria-label={`Seleccionar ${place.name}, ${Math.round(place.elevationM).toLocaleString('es-PE')} m`}
                title={`${place.name} · ${Math.round(place.elevationM).toLocaleString('es-PE')} m`}
              >
                {label}
              </button>
            ))}
          </div>
          {view === 'split' && (field || gfsField) && (
            <>
              <span className={`${styles.badge} ${styles.splitLeft}`}>GFS 27 km</span>
              <span className={`${styles.badge} ${styles.splitRight}`}>IA 3 km</span>
              <SplitDivider fraction={splitFraction} onChange={setSplitFraction} />
            </>
          )}
          {showLegend && (
            <div className={styles.legend}>
              <Legend variable={legendKey} />
            </div>
          )}
          {children}
        </>
      )}
    </div>
  );
}
