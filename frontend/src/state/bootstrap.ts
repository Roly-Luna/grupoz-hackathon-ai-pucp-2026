/** Startup effects: feature detection, health polling and the default day. */

import { useEffect } from 'react';
import { api, describeError, detectFeatures } from '../api/index.ts';
import { defaultTargetTimes } from '../data/index.ts';
import { useAssets } from './assets.tsx';
import { useStore } from './store.ts';

/** The README example day, used as the default when it is available. */
const PREFERRED_DAY = '2024-07-10';

export function useBootstrap(): void {
  const { state, dispatch } = useStore();
  const { meta } = useAssets();
  const healthy = state.health?.status === 'ok' && state.health.model_loaded;
  const featuresComplete = !!state.features && state.features.problems.length === 0;

  // Features: retry every 10 s until both /openapi.json and /v1/model answered.
  useEffect(() => {
    if (featuresComplete) return;
    let alive = true;
    const run = () => {
      void detectFeatures(api, true).then((features) => {
        if (alive) dispatch({ type: 'setFeatures', features });
      });
    };
    run();
    const timer = window.setInterval(run, 10_000);
    return () => {
      alive = false;
      window.clearInterval(timer);
    };
  }, [featuresComplete, dispatch]);

  // Health: every 30 s when healthy, every 5 s otherwise.
  useEffect(() => {
    let alive = true;
    const run = () => {
      api.health({ timeoutMs: 8_000 }).then(
        (health) => alive && dispatch({ type: 'setHealth', health, error: null }),
        (e: unknown) => alive && dispatch({ type: 'setHealth', health: null, error: describeError(e, 1) }),
      );
    };
    run();
    const timer = window.setInterval(run, healthy ? 30_000 : 5_000);
    return () => {
      alive = false;
      window.clearInterval(timer);
    };
  }, [healthy, dispatch]);

  // Default day once the cube metadata is known.
  useEffect(() => {
    if (!meta || state.day) return;
    const day = meta.validDays.includes(PREFERRED_DAY) ? PREFERRED_DAY : meta.validDays[0];
    if (day) dispatch({ type: 'setDay', day, targets: defaultTargetTimes(day) });
  }, [meta, state.day, dispatch]);
}
