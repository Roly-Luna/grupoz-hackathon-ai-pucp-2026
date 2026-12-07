/**
 * Static data assets (grid geometry, named places, GFS test cube) loaded once and shared through a context.
 * The grid and places are small and load first; the 2.8 MB cube loads in parallel.
 */

import { createContext, useContext, useEffect, useState, type ReactNode } from 'react';
import { dataUrl, loadGfsCube, loadGrid, loadPlaces, type GfsCube, type GfsMeta, type Grid, type Place } from '../data/index.ts';

export interface Assets {
  grid: Grid | null;
  places: Place[];
  cube: GfsCube | null;
  /** Cube metadata (valid days, windows), available before the 2.8 MB cube itself. */
  meta: GfsMeta | null;
  /** Spanish message when an asset could not be loaded. */
  error: string | null;
}

const EMPTY: Assets = { grid: null, places: [], cube: null, meta: null, error: null };

const AssetsContext = createContext<Assets>(EMPTY);

const message = (e: unknown): string => (e instanceof Error ? e.message : String(e));

export function AssetsProvider({ children }: { children: ReactNode }) {
  const [assets, setAssets] = useState<Assets>(EMPTY);

  useEffect(() => {
    let alive = true;
    const fail = (e: unknown) => {
      if (alive) setAssets((a) => ({ ...a, error: message(e) }));
    };
    loadGrid().then((grid) => alive && setAssets((a) => ({ ...a, grid })), fail);
    loadPlaces().then((places) => alive && setAssets((a) => ({ ...a, places })), fail);
    fetch(dataUrl('gfs_test.meta.json'))
      .then((r) => (r.ok ? (r.json() as Promise<GfsMeta>) : Promise.reject(new Error(`HTTP ${r.status}`))))
      .then((meta) => alive && setAssets((a) => ({ ...a, meta: a.meta ?? meta })), () => undefined);
    loadGfsCube().then((cube) => alive && setAssets((a) => ({ ...a, cube, meta: cube.meta })), fail);
    return () => {
      alive = false;
    };
  }, []);

  return <AssetsContext.Provider value={assets}>{children}</AssetsContext.Provider>;
}

export function useAssets(): Assets {
  return useContext(AssetsContext);
}
