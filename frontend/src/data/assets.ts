/** Fetch helpers for the static assets in public/data. */

const env = (import.meta as unknown as { env?: { BASE_URL?: string } }).env;
const BASE_URL = env?.BASE_URL ?? '/';

/** URL of a file in public/data, honouring Vite's base path. */
export function dataUrl(file: string): string {
  return `${BASE_URL.replace(/\/?$/, '/')}data/${file}`;
}

async function fetchOk(file: string): Promise<Response> {
  const res = await fetch(dataUrl(file));
  if (!res.ok) throw new Error(`No se pudo cargar ${file} (HTTP ${res.status})`);
  return res;
}

export async function fetchJson<T>(file: string): Promise<T> {
  return (await (await fetchOk(file)).json()) as T;
}

export async function fetchBinary(file: string): Promise<ArrayBuffer> {
  return (await fetchOk(file)).arrayBuffer();
}

/** Memoise an async loader; a failed load is retried on the next call. */
export function cached<T>(load: () => Promise<T>): () => Promise<T> {
  let pending: Promise<T> | null = null;
  return () => {
    pending ??= load().catch((error: unknown) => {
      pending = null;
      throw error;
    });
    return pending;
  };
}
