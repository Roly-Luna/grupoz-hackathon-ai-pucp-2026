/** Story numbers of the hour on screen, computed from the model output and the bundled GFS input. */

/** Share (%) of the finite values below 0 (degC), or null. */
export function belowZeroShare(field: Float32Array | null): number | null {
  if (!field) return null;
  let n = 0;
  let total = 0;
  for (const x of field) {
    if (!Number.isFinite(x)) continue;
    total++;
    if (x < 0) n++;
  }
  return total ? (100 * n) / total : null;
}

/** Minimum of the finite values, or null. */
export function minOf(field: Float32Array | null): number | null {
  if (!field) return null;
  let lo = Infinity;
  for (const x of field) if (Number.isFinite(x) && x < lo) lo = x;
  return Number.isFinite(lo) ? lo : null;
}

/** Number of distinct GFS cells that cover the WRF domain (each pixel's nearest cell). */
export function distinctCells(nearest: Int32Array | null | undefined): number | null {
  return nearest ? new Set(nearest).size : null;
}

export function formatNumber(v: number | null, digits = 1): string {
  if (v === null || !Number.isFinite(v)) return '—';
  return v.toLocaleString('es-PE', { minimumFractionDigits: digits, maximumFractionDigits: digits });
}

/** "−3.7" with a true minus sign. */
export function formatSigned(v: number | null, digits = 1): string {
  return formatNumber(v, digits).replace('-', '−');
}
