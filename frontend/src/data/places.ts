/** Named sites of app_modelo/README.md (public/data/places.json). */

import { cached, fetchJson } from './assets.ts';
import type { Place } from './types.ts';

export const loadPlaces = cached(async (): Promise<Place[]> => {
  const doc = await fetchJson<{ source: string; places: Place[] }>('places.json');
  return doc.places;
});
