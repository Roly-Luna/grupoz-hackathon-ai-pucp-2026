/**
 * End-to-end smoke test of the Andes 3 km UI against the live stack (frontend :3000, model-api and agent-api behind
 * the nginx proxy). One serial journey at 1440x900: controls fit without scrolling, date and hours popovers,
 * predict, 3D view switches, place select + charts (checked against the API), a "¿Y si…?" run, the chat (streamed
 * answer with tool chips, "Obtener recomendación", conversation history: new, list, reopen, delete, reload), and
 * cleanup of every forecast and thread the test created.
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

interface ChatBody {
  thread_id: string;
  message: string;
  context?: { forecast_id?: string; day?: string; place?: string; activity?: string; summary?: string } | null;
}

/**
 * Samples, inside the page every 40 ms, the text length of the streaming bubble and its tool chips, from now until the
 * bubble has appeared and gone (or 180 s).
 */
async function sampleStreaming(page: Page): Promise<{ lengths: number[]; chips: string[] }> {
  return page.evaluate(async () => {
    const lengths: number[] = [];
    const chips = new Set<string>();
    let seen = false;
    const started = Date.now();
    while (Date.now() - started < 180_000) {
      const bubble = document.querySelector('[data-message-role="streaming"]');
      if (bubble) {
        seen = true;
        const text = bubble.querySelector('[class*="streamText"]')?.textContent ?? bubble.querySelector('.markdown')?.textContent ?? '';
        lengths.push(text.length);
        bubble.querySelectorAll('[data-status]').forEach((chip) => chips.add(chip.textContent?.trim() ?? ''));
      } else if (seen) {
        break;
      }
      await new Promise((resolve) => setTimeout(resolve, 40));
    }
    return { lengths, chips: [...chips] };
  });
}

/** Deletes every thread of this browser's client id (read from localStorage). */
async function deleteThreads(page: Page, request: APIRequestContext) {
  const clientId = await page.evaluate(() => localStorage.getItem('andes3km.chat.client.v1')).catch(() => null);
  if (!clientId) return;
  const list = await (await request.get('/agent/v1/threads', { params: { client_id: clientId } })).json();
  for (const t of list.threads as { thread_id: string }[]) {
    const del = await request.delete(`/agent/v1/threads/${t.thread_id}`);
    console.log(`deleted thread ${t.thread_id}: ${del.status()}`);
  }
  const after = await (await request.get('/agent/v1/threads', { params: { client_id: clientId } })).json();
  expect(after.threads).toEqual([]);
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
      // With the live GFS (Open-Meteo) loaded the calendar opens on tonight's month and offers "Esta noche"; the
      // archive months (Jul–Aug 2024) are reached with "Mes anterior".
      const tonight = dialog.getByRole('button', { name: /Esta noche/ });
      if (await tonight.count()) await expect(trigger).toContainText('En vivo');
      for (let i = 0; i < 4 && (await dialog.locator('[data-day="2024-07-01"]').count()) === 0; i++) {
        await dialog.getByRole('button', { name: 'Mes anterior' }).click();
      }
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

    // ---- 8. Caraz: charts update
    await test.step('pick Caraz', async () => {
      const plot = chart(page, 'Temperatura').getByRole('img');
      const before = await plot.getAttribute('aria-label');
      await page.locator('#point-select').selectOption({ label: 'Caraz' });
      await expect(page.locator('#point-select')).toHaveValue(/Caraz/);
      await expect(plot).not.toHaveAttribute('aria-label', before ?? '');
      await expect(page.locator('aside')).toContainText('2,293 m');
      // Activity recommendations moved to the chat panel ("Obtener recomendación"); the left column has none.
      await expect(page.getByTestId('recommendation')).toHaveCount(0);
      await expect(page.getByTestId('chat-recommend')).toBeVisible();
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

    // ---- 10. chat: streamed answer with live tool chips
    const panel = page.getByRole('region', { name: 'Asistente' });
    const threadIds: string[] = [];
    let firstThread = '';
    await test.step('chat streams token by token', async () => {
      const agent = await (await request.get('/agent/health')).json();
      expect(agent).toMatchObject({ status: 'ok', database: 'ok', model_api: 'ok' });
      // Ask about Huaraz with Huaraz on screen.
      await page.locator('#point-select').selectOption({ label: 'Huaraz' });
      await expect(page.locator('#point-select')).toHaveValue(/Huaraz/);
      await expect(page.locator('aside')).toContainText('3,187 m'); // Huaraz's info line, not Caraz's left over
      await expect(page.locator('aside')).toContainText(/Tm[ií]n/);
      const question = '¿Habrá helada esta noche en Huaraz?';
      const chatRequest = page.waitForRequest((r) => r.method() === 'POST' && r.url().endsWith('/agent/v1/chat/stream'));
      const sampler = sampleStreaming(page);
      await panel.getByRole('button', { name: question }).click();
      const body = (await chatRequest).postDataJSON() as ChatBody;
      firstThread = body.thread_id;
      threadIds.push(firstThread);
      expect(body.message).toBe(question); // the context travels apart, not glued to the text
      expect(body.context?.forecast_id).toBe(created[created.length - 1]);
      expect(body.context?.day).toBe('2024-07-10');
      expect(body.context?.place ?? '').toMatch(/Huaraz/);
      expect(body.context?.summary?.length ?? 0).toBeGreaterThan(0);
      await expect(panel.locator('[data-message-role="streaming"]')).toBeVisible();
      await shot(page, '13-chat-streaming');
      const samples = await sampler;
      const grown = [...new Set(samples.lengths.filter((n) => n > 0))];
      console.log(`stream: ${samples.lengths.length} samples, text length grew ${grown.slice(0, 15).join(' → ')}${grown.length > 15 ? ' …' : ''}; chips: ${samples.chips.join(' | ')}`);
      expect(grown.length, 'the bubble text must grow over time').toBeGreaterThanOrEqual(2);
      expect(Math.min(...grown)).toBeLessThan(Math.max(...grown));
      expect(samples.chips.length, 'live tool chips').toBeGreaterThan(0);
      expect(samples.chips.join(' ')).toMatch(/helada|punto|Consultando|Calculando|Buscando|Revisando/i);
      const answer = panel.locator('[data-message-role="assistant"]').last();
      await expect(answer).toBeVisible({ timeout: 180_000 });
      await expect(panel.locator('[data-message-role="streaming"]')).toHaveCount(0);
      await expect(answer.getByTestId('chat-latency')).toHaveText(/\d/);
      await expect(answer.getByText(/Herramientas usadas \(\d+\)/)).toBeVisible();
      await expect(panel.locator('[data-message-role="user"]').last()).toContainText('con contexto del pronóstico');
      await expect(panel.locator('[data-message-role="user"]').last()).not.toContainText(created[created.length - 1]);
      const text = (await answer.textContent()) ?? '';
      console.log('chat answer:', text.trim().slice(0, 300));
      expect(text).toMatch(/°C/);
      expect(text).not.toMatch(/hackathon|kaggle|competencia|concurso|leaderboard/i);
      await shot(page, '14-chat-answer');
    });

    // ---- 11. "Obtener recomendación" for Heladas at Huaraz
    await test.step('recommendation from the chat', async () => {
      const recommend = page.getByTestId('chat-recommend');
      await recommend.locator('#chat-activity').selectOption('frost_protection');
      const chatRequest = page.waitForRequest((r) => r.method() === 'POST' && r.url().endsWith('/agent/v1/chat/stream'));
      const before = await panel.locator('[data-message-role="assistant"]').count();
      await recommend.getByRole('button', { name: 'Obtener recomendación' }).click();
      const body = (await chatRequest).postDataJSON() as ChatBody;
      expect(body.thread_id).toBe(firstThread);
      expect(body.context?.activity).toBe('frost_protection');
      expect(body.message).toMatch(/^¿Cuándo conviene .*helada.* en Huaraz el .*\?$/i);
      await expect(panel.locator('[data-message-role="assistant"]')).toHaveCount(before + 1, { timeout: 180_000 });
      const text = (await panel.locator('[data-message-role="assistant"]').last().textContent()) ?? '';
      console.log('recommendation:', text.trim().slice(0, 300));
      expect(text, 'the recommendation names hours').toMatch(/\b\d{1,2}:\d{2}\b/);
      await expect(page.getByTestId('chat-latency').last()).toHaveText(/\d/);
      await shot(page, '15-chat-recommendation');
    });

    // ---- 12. conversations: new, list, reopen, delete
    await test.step('conversation history', async () => {
      await panel.getByRole('button', { name: 'Nueva conversación', exact: true }).click();
      await expect(panel.locator('[data-message-role]')).toHaveCount(0);
      await expect(panel.getByRole('button', { name: '¿Habrá helada esta noche en Huaraz?' })).toBeVisible();

      // A second, off-topic thread: the agent declines and redirects.
      const chatRequest = page.waitForRequest((r) => r.method() === 'POST' && r.url().endsWith('/agent/v1/chat/stream'));
      await page.locator('#chat-input').fill('¿Quién ganó el mundial de 2022?');
      await page.locator('#chat-input').press('Enter');
      const second = ((await chatRequest).postDataJSON() as ChatBody).thread_id;
      threadIds.push(second);
      expect(second).not.toBe(firstThread);
      await expect(panel.locator('[data-message-role="assistant"]')).toHaveCount(1, { timeout: 180_000 });
      const refusal = (await panel.locator('[data-message-role="assistant"]').textContent()) ?? '';
      console.log('off-topic answer:', refusal.trim());
      expect(refusal).not.toMatch(/Argentina|Messi/i);

      // The drawer lists both threads; the current one is highlighted.
      await panel.getByRole('button', { name: /^Conversaciones/ }).click();
      const drawer = panel.getByRole('dialog', { name: 'Conversaciones' });
      await expect(drawer).toBeVisible();
      const firstItem = drawer.getByRole('button', { name: /^¿Habrá helada esta noche en Huaraz\?/ });
      const secondItem = drawer.getByRole('button', { name: /^¿Quién ganó el mundial de 2022\?/ });
      await expect(firstItem).toBeVisible();
      await expect(secondItem).toHaveAttribute('aria-current', 'true');
      await expect(firstItem).toContainText('2 mensajes'); // two exchanges stored (question + recommendation)
      await shot(page, '16-conversations');

      // Reopen the first thread: its messages come back from the server.
      await firstItem.click();
      await expect(drawer).toBeHidden();
      await expect(panel.locator('[data-message-role="user"]')).toHaveCount(2);
      await expect(panel.locator('[data-message-role="assistant"]')).toHaveCount(2);
      await expect(panel.locator('[data-message-role="user"]').first()).toContainText('¿Habrá helada esta noche en Huaraz?');
      await shot(page, '17-thread-reopened');

      // Delete the off-topic thread from the drawer.
      await panel.getByRole('button', { name: /^Conversaciones/ }).click();
      await expect(drawer.getByRole('button', { name: /^¿Habrá helada esta noche en Huaraz\?/ })).toHaveAttribute('aria-current', 'true');
      await drawer.getByRole('button', { name: 'Borrar la conversación "¿Quién ganó el mundial de 2022?"' }).click();
      await drawer.getByRole('button', { name: 'Borrar', exact: true }).click();
      // The row turns into the confirmation while deleting; wait until the whole row is gone.
      await expect(drawer.getByText('¿Borrar esta conversación?')).toHaveCount(0);
      await expect(drawer.getByRole('button', { name: /^Borrar la conversación "¿Quién ganó/ })).toHaveCount(0);
      await expect(drawer.getByRole('button', { name: /^¿Quién ganó el mundial de 2022\?/ })).toHaveCount(0);
      await expect(drawer.locator('li')).toHaveCount(1);
      await expect.poll(async () => (await request.get(`/agent/v1/threads/${second}/messages`)).status()).toBe(404);
      await shot(page, '18-thread-deleted');
      await page.keyboard.press('Escape');
      await expect(drawer).toBeHidden();
    });

    // ---- 13. layout after the chat: no page scroll, no recommendation line in the left column
    await test.step('layout after chat', async () => {
      const m = await layoutMetrics(page);
      console.log('layout after chat 1440x900', JSON.stringify(m));
      expect(m.scrollHeight).toBeLessThanOrEqual(m.innerHeight + 2);
      expect(m.scrollWidth).toBeLessThanOrEqual(m.innerWidth + 2);
      const left = page.getByRole('complementary', { name: 'Pronóstico y punto' });
      await expect(left.locator('select')).toHaveCount(1); // only the place select
      await expect(left.getByText(/Mejor:/)).toHaveCount(0);
      await expect(page.getByTestId('recommendation')).toHaveCount(0);
      await expect(page.getByRole('button', { name: 'Predecir', exact: true })).toBeEnabled();
    });

    // ---- 14. other desktop sizes
    await test.step('other viewports', async () => {
      for (const [w, h] of [[1512, 982], [1280, 800]] as const) {
        await page.setViewportSize({ width: w, height: h });
        await page.waitForTimeout(800);
        const m = await layoutMetrics(page);
        console.log(`layout ${w}x${h}`, JSON.stringify(m));
        if (w === 1512) expect(m.scrollHeight).toBeLessThanOrEqual(m.innerHeight + 2);
        await shot(page, `19-forecast-${w}x${h}`);
      }
      await page.setViewportSize({ width: 1440, height: 900 });
    });

    // ---- 15. reload: the last conversation reopens
    await test.step('reload reopens the last thread', async () => {
      await page.reload({ waitUntil: 'networkidle' });
      await expect(panel.locator('[data-message-role="user"]')).toHaveCount(2);
      await expect(panel.locator('[data-message-role="user"]').first()).toContainText('¿Habrá helada esta noche en Huaraz?');
      await shot(page, '20-reload-reopened');
    });

    expect(pageErrors, pageErrors.join('\n')).toEqual([]);
    expect(consoleErrors, consoleErrors.join('\n')).toEqual([]);
  } finally {
    // ---- 16. cleanup: forecasts and every thread of this browser
    await deleteForecasts(request, created);
    await deleteThreads(page, request);
  }
});
