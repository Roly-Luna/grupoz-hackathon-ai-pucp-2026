/**
 * End-to-end smoke test of the Andes 3 km UI against the live stack (frontend :3000, model-api and agent-api behind
 * the nginx proxy). One serial journey at 1440x900: controls fit without scrolling, date and hours popovers,
 * predict, 3D view switches, place select + charts (checked against the API), a "¿Y si…?" run, the chat, and
 * cleanup of every forecast the test created.
 */

import fs from 'node:fs';
import path from 'node:path';
import { expect, test, type APIRequestContext, type Locator, type Page } from '@playwright/test';

const SHOTS = process.env.SHOTS ?? path.join(import.meta.dirname, 'screenshots');
const HUARAZ = { lat: -9.527, lon: -77.528 };
const PREDICT_TIMEOUT = 300_000;

fs.mkdirSync(SHOTS, { recursive: true });

async function shot(page: Page, name: string) {
  await page.waitForTimeout(400); // let the WebGL frame and transitions settle
  await page.screenshot({ path: path.join(SHOTS, `${name}.png`) });
}

/** Page scroll height vs viewport, and where the Predecir button sits. */
async function layoutMetrics(page: Page) {
  return page.evaluate(() => {
    const se = document.scrollingElement ?? document.documentElement;
    const btn = [...document.querySelectorAll('button')].find((b) => /^(Predecir|Prediciendo)/.test(b.textContent?.trim() ?? ''));
    const r = btn?.getBoundingClientRect();
    return {
      scrollHeight: se.scrollHeight,
      scrollWidth: se.scrollWidth,
      innerHeight: window.innerHeight,
      innerWidth: window.innerWidth,
      predictTop: r ? Math.round(r.top) : -1,
      predictBottom: r ? Math.round(r.bottom) : -1,
    };
  });
}

/** First number in a text ("−3.7 °C · 19:00" -> -3.7). */
function firstNumber(text: string | null): number {
  const m = (text ?? '').replace(/−/g, '-').replace(/,(?=\d{3}\b)/g, '').match(/-?\d+(?:\.\d+)?/);
  if (!m) throw new Error(`No number in "${text}"`);
  return Number(m[0]);
}

function kpiValue(page: Page, id: string): Locator {
  return page.getByTestId(id).locator('span').nth(1);
}

function chart(page: Page, title: string): Locator {
  return page.locator('aside figure').filter({ has: page.locator('figcaption', { hasText: title }) });
}

/** Clicks Predecir and waits for the POST to answer 201 and the status line to show the new result. */
async function predict(page: Page, created: string[]): Promise<string> {
  const button = page.getByRole('button', { name: 'Predecir', exact: true });
  await expect(button).toBeEnabled();
  const response = page.waitForResponse(
    (r) => r.request().method() === 'POST' && /\/v1\/forecasts$/.test(new URL(r.url()).pathname),
    { timeout: PREDICT_TIMEOUT },
  );
  await button.click();
  await expect(page.getByRole('button', { name: /Prediciendo/ })).toBeVisible();
  const r = await response;
  expect(r.status(), await r.text().catch(() => '')).toBe(201);
  const id = (await r.json()).forecast_id as string;
  created.push(id);
  await expect(page.getByRole('button', { name: 'Predecir', exact: true })).toBeEnabled({ timeout: 60_000 });
  await expect(page.getByText(/\d+ mapas? 3 km en \d+(\.\d)? s/)).toBeVisible();
  return id;
}

async function deleteForecasts(request: APIRequestContext, ids: string[]) {
  for (const id of ids) {
    const del = await request.delete(`/api/v1/forecasts/${id}`);
    expect([204, 404]).toContain(del.status());
    const get = await request.get(`/api/v1/forecasts/${id}`);
    expect(get.status()).toBe(404);
    console.log(`deleted ${id}: DELETE ${del.status()}, GET ${get.status()}`);
  }
}

test('Andes 3 km: predict, explore, chat', async ({ page, request }) => {
  const created: string[] = [];
  const consoleErrors: string[] = [];
  const pageErrors: string[] = [];
  page.on('console', (m) => { if (m.type() === 'error') consoleErrors.push(m.text()); });
  page.on('pageerror', (e) => pageErrors.push(e.message));

  try {
    // ---- 1. health
    await test.step('health', async () => {
      const api = await (await request.get('/api/health')).json();
      expect(api.status).toBe('ok');
      expect(api.model_loaded).toBe(true);
      await page.goto('/', { waitUntil: 'networkidle' });
      await expect(page.getByText('API en línea')).toBeVisible();
      await expect(page.getByText(/Kaggle|0\.52618|jadnet/i)).toHaveCount(0);
      await expect(page.locator('canvas').first()).toBeVisible();
      await expect(page.getByText('Elige fecha y pulsa Predecir')).toBeVisible();
      await shot(page, '01-empty-1440x900');
    });

    // ---- 2. no page scroll, Predecir visible
    await test.step('left controls fit without scrolling', async () => {
      const m = await layoutMetrics(page);
      console.log('layout empty 1440x900', JSON.stringify(m));
      expect(m.scrollHeight).toBeLessThanOrEqual(m.innerHeight + 2);
      expect(m.scrollWidth).toBeLessThanOrEqual(m.innerWidth + 2);
      expect(m.predictTop).toBeGreaterThanOrEqual(0);
      expect(m.predictBottom).toBeLessThanOrEqual(m.innerHeight);
      await expect(page.getByRole('button', { name: 'Predecir', exact: true })).toBeInViewport();
    });

    // ---- 3. date popover
    await test.step('date popover', async () => {
      const trigger = page.getByRole('button', { name: /Fecha:/ });
      await trigger.click();
      const dialog = page.getByRole('dialog', { name: 'Elegir fecha' });
      await expect(dialog).toBeVisible();
      const label = (await trigger.textContent()) ?? '';
      const jul1 = dialog.locator('[data-day="2024-07-01"]');
      await expect(jul1).toBeDisabled();
      await jul1.click({ force: true }); // a disabled day must not be chosen
      await page.waitForTimeout(300);
      await expect(dialog).toBeVisible();
      await expect(trigger).toHaveText(label);
      await expect(dialog.locator('[data-day="2024-07-31"]')).toBeDisabled();
      await shot(page, '02-date-popover');
      // Pick another day first (proves the selection works), then 2024-07-10.
      await dialog.locator('[data-day="2024-07-12"]').click();
      await expect(dialog).toBeHidden();
      await expect(trigger).toContainText('12 jul 2024');
      await trigger.click();
      await page.getByRole('dialog', { name: 'Elegir fecha' }).locator('[data-day="2024-07-10"]').click();
      await expect(page.getByRole('dialog', { name: 'Elegir fecha' })).toBeHidden();
      await expect(trigger).toContainText('10 jul 2024');
      // Esc closes it too.
      await trigger.click();
      await expect(page.getByRole('dialog', { name: 'Elegir fecha' })).toBeVisible();
      await page.keyboard.press('Escape');
      await expect(page.getByRole('dialog', { name: 'Elegir fecha' })).toBeHidden();
    });

    // ---- 4. hours popover: Noche
    await test.step('hours popover: Noche', async () => {
      const trigger = page.getByRole('button', { name: /Horas:/ });
      await expect(trigger).toContainText('9 horas');
      await trigger.click();
      const dialog = page.getByRole('dialog', { name: 'Elegir horas' });
      await expect(dialog).toBeVisible();
      await dialog.getByRole('button', { name: 'Noche', exact: true }).click();
      await expect(dialog.locator('button[aria-pressed="true"]')).toHaveCount(5);
      await shot(page, '03-hours-popover');
      await page.keyboard.press('Escape');
      await expect(dialog).toBeHidden();
      await expect(trigger).toContainText('5 horas · 19:00 → 07:00');
    });

    // ---- 5. predict
    let firstId = '';
    await test.step('predict', async () => {
      firstId = await predict(page, created);
      await expect(page.locator('button[data-tick]')).toHaveCount(5);
      for (const id of ['kpi-tmin', 'kpi-frost', 'kpi-detail', 'kpi-speed']) {
        await expect(kpiValue(page, id)).toHaveText(/\d/);
      }
      await expect(kpiValue(page, 'kpi-detail')).toContainText('2,450');
      await expect(chart(page, 'Temperatura')).toBeVisible();
      await expect(page.getByText('Elige fecha y pulsa Predecir')).toHaveCount(0);
      const m = await layoutMetrics(page);
      console.log('layout forecast 1440x900', JSON.stringify(m));
      expect(m.scrollHeight).toBeLessThanOrEqual(m.innerHeight + 2);
      await shot(page, '04-forecast-temperature');
    });

    // ---- 6. variables, views, scrubber
    await test.step('switch variable, view and hour', async () => {
      const variable = page.getByRole('radiogroup', { name: 'Variable' });
      const view = page.getByRole('radiogroup', { name: 'Vista' });
      await variable.getByRole('radio', { name: 'Humedad' }).click();
      await expect(variable.getByRole('radio', { name: 'Humedad' })).toHaveAttribute('aria-checked', 'true');
      await shot(page, '05-humidity');
      await variable.getByRole('radio', { name: 'Viento' }).click();
      await expect(variable.getByRole('radio', { name: 'Viento' })).toHaveAttribute('aria-checked', 'true');
      await shot(page, '06-wind');
      await variable.getByRole('radio', { name: 'Temperatura' }).click();
      await view.getByRole('radio', { name: 'GFS 27 km' }).click();
      await expect(view.getByRole('radio', { name: 'GFS 27 km' })).toHaveAttribute('aria-checked', 'true');
      await shot(page, '07-gfs-27km');
      await view.getByRole('radio', { name: 'Comparar' }).click();
      await expect(view.getByRole('radio', { name: 'Comparar' })).toHaveAttribute('aria-checked', 'true');
      await shot(page, '08-compare');
      await view.getByRole('radio', { name: 'IA 3 km' }).click();
      const ticks = page.locator('button[data-tick]');
      await ticks.nth(3).click();
      await expect(ticks.nth(3)).toHaveAttribute('aria-pressed', 'true');
      await expect(chart(page, 'Temperatura').locator('figcaption')).toContainText('04:00');
      await shot(page, '09-scrubber-04h');
    });

    // ---- 7. data spot check: Huaraz chart value == API point value for the selected hour
    await test.step('Huaraz chart equals the API point endpoint', async () => {
      await expect(page.locator('#point-select')).toHaveValue(/Huaraz/);
      await page.mouse.move(5, 5);
      const index = 3;
      const api = await (await request.get(`/api/v1/forecasts/${firstId}/point`, { params: HUARAZ })).json();
      const row = api.series[index];
      const t = firstNumber(await chart(page, 'Temperatura').locator('figcaption').textContent());
      const rh = firstNumber(await chart(page, 'Humedad').locator('figcaption').textContent());
      const wind = firstNumber(await chart(page, 'Viento').locator('figcaption').textContent());
      console.log(`Huaraz ${row.valid_time}: chart T ${t} RH ${rh} wind ${wind} | API T ${row.t_c} RH ${row.rh} wind ${row.wind_speed_ms}`);
      expect(Math.abs(t - row.t_c)).toBeLessThanOrEqual(0.051);
      expect(Math.abs(rh - row.rh)).toBeLessThanOrEqual(0.51);
      expect(Math.abs(wind - row.wind_speed_ms)).toBeLessThanOrEqual(0.051);
    });

    // ---- 8. Caraz: charts update, recommendation line
    await test.step('pick Caraz', async () => {
      const plot = chart(page, 'Temperatura').getByRole('img');
      const before = await plot.getAttribute('aria-label');
      await page.locator('#point-select').selectOption({ label: 'Caraz' });
      await expect(page.locator('#point-select')).toHaveValue(/Caraz/);
      await expect(plot).not.toHaveAttribute('aria-label', before ?? '');
      await expect(page.locator('aside')).toContainText('2,293 m');
      const rec = page.getByTestId('recommendation');
      await expect(rec).toBeVisible();
      await expect(rec).not.toContainText('Consultando', { timeout: 60_000 });
      await expect(rec).toContainText(/helada|Helada/);
      console.log('recommendation (Caraz):', (await rec.textContent())?.trim());
      await shot(page, '10-caraz');
    });

    // ---- 9. ¿Y si…? ΔT −3 °C: Tmin goes down
    await test.step('what-if ΔT −3 °C', async () => {
      const ticks = page.locator('button[data-tick]');
      await ticks.nth(0).click();
      const tminBefore = firstNumber(await kpiValue(page, 'kpi-tmin').textContent());
      const trigger = page.getByRole('button', { name: /Escenario:/ });
      await trigger.click();
      const dialog = page.getByRole('dialog', { name: 'Ajustar escenario' });
      const slider = dialog.getByRole('slider', { name: 'Temperatura' });
      await slider.focus();
      for (let i = 0; i < 6; i++) await slider.press('ArrowLeft');
      await expect(slider).toHaveAttribute('aria-valuetext', /[−-]3 °C/);
      await shot(page, '11-what-if-popover');
      await page.keyboard.press('Escape');
      await expect(trigger).toContainText(/[−-]3 °C/);
      await predict(page, created);
      await ticks.nth(0).click();
      const tminAfter = firstNumber(await kpiValue(page, 'kpi-tmin').textContent());
      console.log(`Tmin at the first hour: ${tminBefore} -> ${tminAfter} °C with ΔT −3`);
      expect(tminAfter).toBeLessThan(tminBefore - 1);
      await shot(page, '12-what-if-result');
    });

    // ---- 10. chat
    await test.step('chat', async () => {
      const agentOk = await request.get('/agent/health').then((r) => r.ok()).catch(() => false);
      const panel = page.getByRole('region', { name: 'Asistente' });
      const chatRequest = agentOk
        ? page.waitForRequest((r) => r.method() === 'POST' && r.url().includes('/agent/v1/chat'), { timeout: 30_000 })
        : null;
      await panel.getByRole('button', { name: '¿Habrá helada esta noche en Huaraz?' }).click();
      const outcome = panel.locator('[data-message-role="assistant"], [data-message-role="error"], [data-testid="chat-status"]');
      await expect(outcome.first()).toBeVisible({ timeout: 180_000 });
      if (agentOk) {
        const body = (await chatRequest!).postDataJSON() as { thread_id: string; message: string };
        expect(body.thread_id).toBeTruthy();
        expect(body.message).toContain(created[created.length - 1]); // forecast context block was sent
        expect(body.message).toContain('¿Habrá helada esta noche en Huaraz?');
        await expect(panel.locator('[data-message-role="user"]')).toContainText('con contexto del pronóstico');
        await expect(panel.locator('[data-message-role="user"]')).not.toContainText(created[created.length - 1]);
        const answer = panel.locator('[data-message-role="assistant"]').first();
        await expect(answer).toBeVisible();
        console.log('chat answer:', (await answer.textContent())?.trim().slice(0, 300));
      } else {
        await expect(panel.getByTestId('chat-status')).toContainText('Asistente no disponible');
      }
      await expect(page.getByRole('button', { name: 'Predecir', exact: true })).toBeEnabled();
      await shot(page, '13-chat');
    });

    // ---- 11. other desktop sizes
    await test.step('other viewports', async () => {
      for (const [w, h] of [[1512, 982], [1280, 800]] as const) {
        await page.setViewportSize({ width: w, height: h });
        await page.waitForTimeout(800);
        const m = await layoutMetrics(page);
        console.log(`layout ${w}x${h}`, JSON.stringify(m));
        if (w === 1512) expect(m.scrollHeight).toBeLessThanOrEqual(m.innerHeight + 2);
        await shot(page, `14-forecast-${w}x${h}`);
      }
      await page.setViewportSize({ width: 1440, height: 900 });
    });

    expect(pageErrors, pageErrors.join('\n')).toEqual([]);
    expect(consoleErrors, consoleErrors.join('\n')).toEqual([]);
  } finally {
    // ---- 12. cleanup
    await deleteForecasts(request, created);
  }
});
