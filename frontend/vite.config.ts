import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

// The browser always calls same-origin /api/*. In production nginx proxies it to the model API
// (see nginx.conf); in development the Vite server does the same against the local container.
// /v1/* is proxied unchanged too: the API builds absolute links (links.maps[*].t, ...) from the Host it receives,
// so with the original Host kept (changeOrigin: false) those links point back at this server and still work.
const API_TARGET = process.env.VITE_API_TARGET ?? 'http://localhost:8000';
// The chat panel calls same-origin /agent/* (agent API, app/), proxied like nginx's location /agent/.
const AGENT_TARGET = process.env.VITE_AGENT_TARGET ?? 'http://localhost:8001';

const apiProxy = {
  '/api': {
    target: API_TARGET,
    changeOrigin: false,
    rewrite: (path: string) => path.replace(/^\/api/, ''),
  },
  '/v1': {
    target: API_TARGET,
    changeOrigin: false,
  },
  '/agent': {
    target: AGENT_TARGET,
    changeOrigin: true,
    rewrite: (path: string) => path.replace(/^\/agent/, ''),
  },
};

export default defineConfig({
  plugins: [react()],
  server: {
    host: true,
    port: 5173,
    proxy: apiProxy,
  },
  preview: {
    port: 4173,
    proxy: apiProxy,
  },
  build: {
    target: 'es2022',
    sourcemap: false,
    chunkSizeWarningLimit: 1500,
  },
});
