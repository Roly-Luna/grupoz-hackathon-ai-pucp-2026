/**
 * Static data assets (grid geometry, named places) and the GFS input, loaded once and shared through a context.
 *
 * The GFS comes from two sources merged into one cube:
 *  - live: the current GFS forecast from Open-Meteo, cached by the model API (GET /v1/gfs/latest);
 *  - archive: the GFS of the test period, Jul–Aug 2024 (public/data/gfs_test.bin, 2.8 MB).
 * The app works with either one; when both are loaded their days share the calendar.
 */

import { createContext, useContext, useEffect, useMemo, useState, type ReactNode } from 'react';
import {
  dataUrl,
  fetchLiveGfs,
  loadGfsCube,
  loadGrid,
  loadPlaces,
  mergeGfsParts,
  type GfsCube,
  type GfsMeta,
  type GfsPart,
  type Grid,
  type LiveGfsInfo,
  type Place,
} from '../data/index.ts';

export type LiveStatus = 'loading' | 'ok' | 'error';

export interface Assets {
  grid: Grid | null;
  places: Place[];
  /** Live and archived GFS merged (null until at least one is loaded). */
  cube: GfsCube | null;
  /** Metadata of the merged cube (valid days, windows); the archive's alone until the cubes arrive. */
  meta: GfsMeta | null;
  /** The current GFS from Open-Meteo: status, and its download info when loaded. */
  liveStatus: LiveStatus;
  live: LiveGfsInfo | null;
  liveError: string | null;
  /** Spanish message when an asset could not be loaded. */
  error: string | null;
}

interface Loaded {
  grid: Grid | null;
  places: Place[];
  archiveMeta: GfsMeta | null;
  archive: GfsPart | null;
  livePart: GfsPart | null;
  live: LiveGfsInfo | null;
  liveStatus: LiveStatus;
  liveError: string | null;
  archiveError: string | null;
  error: string | null;
}

const EMPTY: Loaded = {
  grid: null,
  places: [],
  archiveMeta: null,
  archive: null,
  livePart: null,
  live: null,
  liveStatus: 'loading',
  liveError: null,
  archiveError: null,
  error: null,
};

const AssetsContext = createContext<Assets>({
  grid: null, places: [], cube: null, meta: null, liveStatus: 'loading', live: null, liveError: null, error: null,
});

const message = (e: unknown): string => (e instanceof Error ? e.message : String(e));

export function AssetsProvider({ children }: { children: ReactNode }) {
  const [loaded, setLoaded] = useState<Loaded>(EMPTY);

  useEffect(() => {
    let alive = true;
    const update = (patch: Partial<Loaded>) => alive && setLoaded((a) => ({ ...a, ...patch }));
    const fail = (e: unknown) => update({ error: message(e) });
    loadGrid().then((grid) => update({ grid }), fail);
    loadPlaces().then((places) => update({ places }), fail);
    fetch(dataUrl('gfs_test.meta.json'))
      .then((r) => (r.ok ? (r.json() as Promise<GfsMeta>) : Promise.reject(new Error(`HTTP ${r.status}`))))
      .then((archiveMeta) => alive && setLoaded((a) => ({ ...a, archiveMeta: a.archiveMeta ?? archiveMeta })), () => undefined);
    loadGfsCube().then(
      (cube) => update({ archive: { meta: cube.meta, values: cube.cube }, archiveMeta: cube.meta }),
      (e: unknown) => update({ archiveError: message(e) }),
    );
    fetchLiveGfs(null).then(
      ({ part, info }) => update({ livePart: part, live: info, liveStatus: 'ok', liveError: null }),
      (e: unknown) => update({ liveStatus: 'error', liveError: message(e) }),
    );
    return () => {
      alive = false;
    };
  }, []);

  const cube = useMemo(() => {
    const parts = [loaded.archive, loaded.livePart].filter((p): p is GfsPart => p !== null);
    return parts.length > 0 ? mergeGfsParts(parts) : null;
  }, [loaded.archive, loaded.livePart]);

  const value = useMemo<Assets>(() => {
    const bothFailed = loaded.archiveError !== null && loaded.liveStatus === 'error';
    return {
      grid: loaded.grid,
      places: loaded.places,
      cube,
      meta: cube?.meta ?? loaded.archiveMeta,
      liveStatus: loaded.liveStatus,
      live: loaded.live,
      liveError: loaded.liveError,
      error: loaded.error ?? (bothFailed ? `No se pudo cargar el GFS: ${loaded.liveError}; ${loaded.archiveError}` : null),
    };
  }, [loaded, cube]);

  return <AssetsContext.Provider value={value}>{children}</AssetsContext.Provider>;
}

export function useAssets(): Assets {
  return useContext(AssetsContext);
}
