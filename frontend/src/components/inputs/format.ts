/** Short Spanish labels used by the compact input controls (Lima local time = UTC-5, no DST). */

const LIMA_OFFSET_MS = 5 * 3600_000;

const clean = (text: string) => text.replace(/\./g, '').replace(/,/g, '');

/** "mié 10 jul 2024" for a YYYY-MM-DD day. */
export function shortDayLabel(day: string): string {
  const d = new Date(`${day}T12:00:00Z`);
  return clean(d.toLocaleDateString('es-PE', { weekday: 'short', day: 'numeric', month: 'short', year: 'numeric', timeZone: 'UTC' }));
}

/** "19:00" in Lima for an ISO UTC time. */
export function limaHour(iso: string): string {
  const d = new Date(Date.parse(iso) - LIMA_OFFSET_MS);
  return `${String(d.getUTCHours()).padStart(2, '0')}:00`;
}

/** "mar 9" (Lima calendar day) for an ISO UTC time. */
export function limaShortDay(iso: string): string {
  const d = new Date(Date.parse(iso) - LIMA_OFFSET_MS);
  return clean(d.toLocaleDateString('es-PE', { weekday: 'short', day: 'numeric', timeZone: 'UTC' }));
}

/** "00Z" for an ISO UTC time. */
export function utcHour(iso: string): string {
  return `${String(new Date(iso).getUTCHours()).padStart(2, '0')}Z`;
}

/** "+2", "−3,5" style signed number (Unicode minus). */
export function signed(value: number, digits = 1): string {
  const abs = Math.abs(value).toLocaleString('es-PE', { maximumFractionDigits: digits });
  return `${value > 0 ? '+' : value < 0 ? '−' : ''}${abs}`;
}

/** "YYYY-MM-DD" n days after `day`. */
export function addDays(day: string, n: number): string {
  return new Date(Date.parse(`${day}T12:00:00Z`) + n * 86_400_000).toISOString().slice(0, 10);
}
