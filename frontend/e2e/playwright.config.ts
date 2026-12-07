import { defineConfig } from '@playwright/test';

/**
 * Smoke test against the running stack (frontend on :3000 with model-api and agent-api behind its proxy).
 * Run from the repo root (no Node on the host):
 *   docker run --rm --network host -e SHOTS=/shots -v "$PWD/frontend/e2e":/e2e -v /tmp/shots:/shots -w /e2e \
 *     mcr.microsoft.com/playwright:v1.65.2-noble sh -c "npm ci --no-audit --no-fund && npx playwright test"
 */
export default defineConfig({
  testDir: '.',
  testMatch: /.*\.spec\.ts$/,
  timeout: 15 * 60_000,
  expect: { timeout: 30_000 },
  workers: 1,
  retries: 0,
  reporter: [['list']],
  outputDir: process.env.SHOTS ? `${process.env.SHOTS}/test-results` : 'test-results',
  use: {
    baseURL: process.env.BASE ?? 'http://localhost:3000',
    viewport: { width: 1440, height: 900 },
    actionTimeout: 30_000,
    navigationTimeout: 60_000,
    launchOptions: {
      // WebGL without a GPU: ANGLE on SwiftShader.
      args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'],
    },
  },
});
