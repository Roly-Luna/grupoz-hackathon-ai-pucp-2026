/** Formatting helpers shared by the result panels (UI text in Spanish, times in America/Lima). */

const LIMA = 'America/Lima';

const timeFmt = new Intl.DateTimeFormat('es-PE', { timeZone: LIMA, hour: '2-digit', minute: '2-digit', hour12: false });
const dayFmt = new Intl.DateTimeFormat('es-PE', { timeZone: LIMA, weekday: 'short', day: '2-digit', month: 'short' });
const utcTimeFmt = new Intl.DateTimeFormat('es-PE', { timeZone: 'UTC', hour: '2-digit', minute: '2-digit', hour12: false });

/** "19:00" in Lima time (UTC-5) from any ISO date-time, with or without an offset. */
export function localTime(iso: string): string {
  return timeFmt.format(new Date(iso));
}

/** "mar., 09 jul." in Lima time. */
export function localDay(iso: string): string {
  return dayFmt.format(new Date(iso));
}

/** "00:00 UTC". */
export function utcTime(iso: string): string {
  return `${utcTimeFmt.format(new Date(iso))} UTC`;
}

/** "10 jul. 00:00 UTC". */
export function utcDayTime(iso: string): string {
  const d = new Date(iso);
  return `${d.toISOString().slice(0, 10)} ${utcTimeFmt.format(d)} UTC`;
}

/** "19:00–04:00", or "mar 9 19:00 – mié 10 19:00" when the local days differ. */
export function localRange(startIso: string, endIso: string): string {
  const a = shortDay(startIso);
  const b = shortDay(endIso);
  return a === b ? `${localTime(startIso)}–${localTime(endIso)}` : `${a} ${localTime(startIso)} – ${b} ${localTime(endIso)}`;
}

function shortDay(iso: string): string {
  return new Intl.DateTimeFormat('es-PE', { timeZone: LIMA, weekday: 'short', day: 'numeric' })
    .format(new Date(iso))
    .replace('.', '')
    .replace(',', '');
}

/** Number with a fixed number of decimals in Spanish notation; "—" for missing values. */
export function num(value: number | null | undefined, digits = 1): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return '—';
  return value.toLocaleString('es-PE', { minimumFractionDigits: digits, maximumFractionDigits: digits });
}

/** Integer with thousands separators. */
export function int(value: number | null | undefined): string {
  return num(value, 0);
}

/** "-9.5270°, -77.5280°". */
export function latLon(lat: number, lon: number): string {
  return `${lat.toFixed(4)}°, ${lon.toFixed(4)}°`;
}

/** Cardinal direction (Spanish) of a "from" direction in degrees. */
export function cardinal(deg: number): string {
  const names = ['N', 'NE', 'E', 'SE', 'S', 'SO', 'O', 'NO'];
  return names[Math.round((((deg % 360) + 360) % 360) / 45) % 8] ?? 'N';
}

/** Compact file-safe stamp of a valid time: "20240710T0000Z". */
export function fileStamp(iso: string): string {
  return iso.replace(/[-:]/g, '').replace(/\.\d+/, '').replace(/Z$/, 'Z');
}

const shortDayFmt = new Intl.DateTimeFormat('es-PE', { timeZone: LIMA, weekday: 'short', day: 'numeric' });

export interface HourTick {
  /** "19:00" in Lima time. */
  time: string;
  /** "mar 9" on the first tick and whenever the local day changes, else null. */
  day: string | null;
  /** "00:00 UTC". */
  utc: string;
}

/** Local time labels for a series of valid times, with the day shown where it changes. */
export function hourTicks(times: readonly string[]): HourTick[] {
  let prevDay = '';
  return times.map((iso) => {
    const day = shortDayFmt.format(new Date(iso)).replace('.', '').replace(',', '');
    const tick = { time: localTime(iso), day: day !== prevDay ? day : null, utc: utcTime(iso) };
    prevDay = day;
    return tick;
  });
}
