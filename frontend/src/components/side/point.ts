/** Selected-point helpers shared by the left column (and usable by the chat context). */

import type { Place } from '../../data/index.ts';
import type { LatLon } from '../../state/store.ts';

export const SERIES_COLORS = {
  t: '#f46d43',
  rh: '#4cbfa8',
  wind: '#c957b4',
  frost: '#9fd8ff',
} as const;

/** The Huaraz entry of places.json, else the first place, else the README's Huaraz coordinates. */
export function defaultPlace(places: readonly Place[]): LatLon & { name: string } {
  const huaraz = places.find((p) => p.name.toLowerCase().startsWith('huaraz')) ?? places[0];
  return huaraz ? { name: huaraz.name, lat: huaraz.lat, lon: huaraz.lon } : { name: 'Huaraz', lat: -9.527, lon: -77.528 };
}

/** Cache key fragment of a point (4 decimals). */
export function pointKey(point: LatLon): string {
  return `${point.lat.toFixed(4)},${point.lon.toFixed(4)}`;
}

/** The named place at exactly this point, if any. */
export function placeAt(places: readonly Place[], point: LatLon): Place | undefined {
  const key = pointKey(point);
  return places.find((p) => pointKey(p) === key);
}

/** "Huaraz" from "Huaraz, ciudad". */
export function shortPlaceName(name: string): string {
  return name.split(',')[0].trim();
}

/** Cache key of GET /point, shared with anyone who wants the same series without refetching. */
export function pointQueryKey(forecastId: string, point: LatLon): string {
  return `point:${forecastId}:${pointKey(point)}`;
}
