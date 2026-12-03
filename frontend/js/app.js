import {
    buildFallbackPrediction,
    checkSystemHealth,
    createPrediction,
    fetchModelMetadata,
    getPredictionById,
    sendChatMessage,
} from './api.js';
import { CordilleraGridMap } from './climate-grid.js';

const THEME_KEY = 'cordillera-theme';

const state = {
    theme: document.documentElement.getAttribute('data-theme') === 'dark' ? 'dark' : 'light',
    role: 'agricultor',
    row: 32,
    col: 16,
    date: '2024-07-02',
    hour: '12',
    demoMode: false,
    threadId: `ancash-${Math.random().toString(36).slice(2, 8)}`,
    latestResponse: null,
    cellMap: new Map(),
    history: [],
};

const dom = {
    modelBadge: document.getElementById('model-badge'),
    modelSubtitle: document.getElementById('model-subtitle'),
    btnTheme: document.getElementById('btn-theme'),
    themeIcon: document.getElementById('theme-icon'),
    themeLabel: document.getElementById('theme-label'),

    statusModel: document.getElementById('status-model'),
    statusAgent: document.getElementById('status-agent'),
    statusDb: document.getElementById('status-db'),
    errorBanner: document.getElementById('error-banner'),
    errorTitle: document.getElementById('error-title'),
    errorMessage: document.getElementById('error-message'),
    btnRetry: document.getElementById('btn-retry'),
    btnDemoFallback: document.getElementById('btn-demo-fallback'),
    dataModeTitle: document.getElementById('data-mode-title'),
    dataModeDetail: document.getElementById('data-mode-detail'),

    presetLocation: document.getElementById('preset-location'),
    inputRow: document.getElementById('input-row'),
    inputCol: document.getElementById('input-col'),
    inputDate: document.getElementById('input-date'),
    inputHour: document.getElementById('input-hour'),
    chkFullGrid: document.getElementById('chk-full-grid'),
    predictionForm: document.getElementById('prediction-form'),
    btnPredict: document.getElementById('btn-predict'),

    submissionId: document.getElementById('current-submission-id'),
    riskBadge: document.getElementById('risk-badge'),
    kpiTemp: document.getElementById('kpi-temp'),
    kpiTempK: document.getElementById('kpi-temp-k'),
    kpiRh: document.getElementById('kpi-rh'),
    kpiWind: document.getElementById('kpi-wind'),
    kpiWindDir: document.getElementById('kpi-wind-dir'),
    kpiUv: document.getElementById('kpi-uv'),

    historyList: document.getElementById('history-list'),
    btnExportCsv: document.getElementById('btn-export-csv'),

    viewportLoader: document.getElementById('viewport-loader'),
    legendTitle: document.getElementById('legend-title'),
    legendBar: document.getElementById('legend-bar'),
    legendMin: document.getElementById('legend-min'),
    legendMid: document.getElementById('legend-mid'),
    legendMax: document.getElementById('legend-max'),
    inspectorCoords: document.getElementById('inspector-coords'),
    inspectorElev: document.getElementById('inspector-elev'),
    btnToggleWind: document.getElementById('btn-toggle-wind'),
    btnFocusCell: document.getElementById('btn-focus-cell'),

    threadLabel: document.getElementById('thread-label'),
    btnNewThread: document.getElementById('btn-new-thread'),
    chatFeed: document.getElementById('chat-feed'),
    chatForm: document.getElementById('chat-form'),
    chatInput: document.getElementById('chat-input'),
    btnSendChat: document.getElementById('btn-send-chat'),

    helpModal: document.getElementById('help-modal'),
    btnHelp: document.getElementById('btn-help'),
    btnCloseHelp: document.getElementById('btn-close-help'),
};

let climateGrid = null;

const SUN_SVG =
    '<svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41"/></svg>';
const MOON_SVG =
    '<svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 3a6 6 0 0 0 9 9 9 9 0 1 1-9-9Z"/></svg>';

function applyTheme(theme) {
    state.theme = theme === 'dark' ? 'dark' : 'light';
    document.documentElement.setAttribute('data-theme', state.theme);
    try {
        localStorage.setItem(THEME_KEY, state.theme);
    } catch {
        // Ignorar si storage está bloqueado.
    }

    const isDark = state.theme === 'dark';
    dom.btnTheme.setAttribute('aria-pressed', String(isDark));
    dom.themeIcon.innerHTML = isDark ? SUN_SVG : MOON_SVG;
    dom.themeLabel.textContent = isDark ? 'Claro' : 'Oscuro';

    if (climateGrid) {
        climateGrid.setTheme(state.theme);
    }
}

function buildValidTimeIso() {
    return `${state.date}T${state.hour}:00:00Z`;
}

function buildSubmissionId() {
    const stamp = `${state.date.replaceAll('-', '')}${state.hour}`;
    const r = String(state.row).padStart(2, '0');
    const c = String(state.col).padStart(2, '0');
    return `${stamp}_${r}_${c}`;
}

function windDirectionLabel(u, v) {
    const angle = (Math.atan2(-u, -v) * 180) / Math.PI;
    const dirs = ['N', 'NE', 'E', 'SE', 'S', 'SO', 'O', 'NO'];
    const idx = Math.round(((angle + 360) % 360) / 45) % 8;
    return dirs[idx];
}

function updateStatusPill(el, online) {
    el.classList.toggle('is-online', online);
    el.classList.toggle('is-offline', !online);
}

async function refreshHealth() {
    const health = await checkSystemHealth();
    updateStatusPill(dom.statusModel, health.model);
    updateStatusPill(dom.statusAgent, health.agent);
    updateStatusPill(dom.statusDb, health.database);

    if (!health.model && !state.demoMode) {
        dom.errorTitle.textContent = 'Model API (:8000) no disponible';
        dom.errorMessage.textContent = 'Verifica Docker Compose o activa el Modo Simulación para probar la interfaz.';
        dom.errorBanner.classList.remove('is-hidden');
    } else {
        dom.errorBanner.classList.add('is-hidden');
    }
}

function syncDateHourFromInputs() {
    if (dom.inputDate.value) state.date = dom.inputDate.value;
    if (dom.inputHour.value) state.hour = dom.inputHour.value;
    dom.submissionId.textContent = buildSubmissionId();
}

function syncCellSelection(row, col, fromMap = false) {
    state.row = Math.max(0, Math.min(69, Number(row) || 0));
    state.col = Math.max(0, Math.min(34, Number(col) || 0));
    dom.inputRow.value = state.row;
    dom.inputCol.value = state.col;

    dom.submissionId.textContent = buildSubmissionId();
    dom.inspectorCoords.textContent = `Fila ${state.row}, columna ${state.col}`;
    if (climateGrid) {
        dom.inspectorElev.textContent = 'Malla del modelo · sin coordenadas geográficas';
        if (!fromMap) climateGrid.selectCell(state.row, state.col);
    }

    const cell = state.cellMap.get(`${state.row}_${state.col}`);
    if (cell) {
        renderCellKPIs(cell);
    }
}

function evaluateRisk() {
    // No se emiten alertas agrícolas: faltan validación local y umbrales por cultivo.
    return { level: 'info', label: 'Estimación · no es alerta' };
}

function renderCellKPIs(cell) {
    const tempC = cell.T - 273.15;
    const windMs = Math.hypot(cell.U, cell.V);
    const windKmh = windMs * 3.6;

    dom.kpiTemp.textContent = `${tempC.toFixed(1)} °C`;
    dom.kpiTempK.textContent = `${cell.T.toFixed(2)} K`;
    dom.kpiRh.textContent = `${cell.RH.toFixed(1)} %`;
    dom.kpiWind.textContent = `${windKmh.toFixed(1)} km/h`;
    dom.kpiWindDir.textContent = `Dir: ${windDirectionLabel(cell.U, cell.V)} (${windMs.toFixed(1)} m/s)`;
    dom.kpiUv.textContent = `${cell.U.toFixed(2)} / ${cell.V.toFixed(2)}`;

    const risk = evaluateRisk();
    dom.riskBadge.className = `risk-badge risk-badge--${risk.level}`;
    dom.riskBadge.textContent = risk.label;
}

function renderHistory() {
    if (state.history.length === 0) return;
    dom.historyList.innerHTML = '';

    for (const item of state.history) {
        const li = document.createElement('li');
        li.className = 'history-item';
        li.tabIndex = 0;
        li.setAttribute('role', 'button');
        li.setAttribute('aria-label', `Abrir exploración del ${item.stamp}`);
        li.title = 'Abrir esta exploración guardada';

        const code = document.createElement('code');
        code.textContent = `${item.id.slice(0, 8)}…`;
        const label = document.createElement('span');
        label.textContent = `${item.stamp} (${item.count} celdas)`;

        li.append(code, label);
        const openItem = () => loadSavedPrediction(item.id);
        li.addEventListener('click', openItem);
        li.addEventListener('keydown', (event) => {
            if (event.key === 'Enter' || event.key === ' ') {
                event.preventDefault();
                openItem();
            }
        });
        dom.historyList.appendChild(li);
    }
}

async function loadSavedPrediction(predictionId) {
    if (predictionId.startsWith('sim-')) return;
    dom.viewportLoader.classList.remove('is-hidden');
    try {
        const data = await getPredictionById(predictionId);
        applyPredictionResponse(data, false);
    } catch (err) {
        appendMessage('assistant', `No se pudo recuperar el registro: ${err.message}`);
    } finally {
        dom.viewportLoader.classList.add('is-hidden');
    }
}

function applyPredictionResponse(data, recordInHistory = true) {
    state.latestResponse = data;
    state.cellMap.clear();

    for (const p of data.predictions) {
        state.cellMap.set(`${p.row}_${p.col}`, p);
    }

    const firstValidTime = data.predictions[0]?.valid_time;
    if (typeof firstValidTime === 'string' && firstValidTime.length >= 13) {
        state.date = firstValidTime.slice(0, 10);
        state.hour = firstValidTime.slice(11, 13);
        dom.inputDate.value = state.date;
        dom.inputHour.value = state.hour;
    }

    if (climateGrid) {
        climateGrid.updatePredictions(data.predictions);
    }

    const activeCell = state.cellMap.get(`${state.row}_${state.col}`) || data.predictions[0];
    if (activeCell) {
        syncCellSelection(activeCell.row, activeCell.col, false);
        renderCellKPIs(activeCell);
    }

    dom.btnExportCsv.disabled = false;

    if (recordInHistory) {
        state.history.unshift({
            id: data.prediction_id,
            stamp: `${state.date} ${state.hour}h`,
            count: data.count,
        });
        state.history = state.history.slice(0, 6);
        renderHistory();
    }
}

async function runPredictionRequest(event) {
    if (event) event.preventDefault();

    state.row = Math.max(0, Math.min(69, Number(dom.inputRow.value) || 0));
    state.col = Math.max(0, Math.min(34, Number(dom.inputCol.value) || 0));
    state.date = dom.inputDate.value;
    state.hour = dom.inputHour.value;
    dom.submissionId.textContent = buildSubmissionId();

    const validTimeIso = buildValidTimeIso();
    const cells = dom.chkFullGrid.checked ? null : [{ row: state.row, col: state.col }];

    dom.viewportLoader.classList.remove('is-hidden');
    dom.btnPredict.disabled = true;

    try {
        const data = state.demoMode
            ? buildFallbackPrediction(validTimeIso)
            : await createPrediction({ validTimeIso, cells });

        applyPredictionResponse(data, true);
        dom.errorBanner.classList.add('is-hidden');
    } catch (err) {
        dom.errorTitle.textContent = 'No se pudo generar la estimación';
        dom.errorMessage.textContent = err.message;
        dom.errorBanner.classList.remove('is-hidden');
    } finally {
        dom.viewportLoader.classList.add('is-hidden');
        dom.btnPredict.disabled = false;
    }
}

function appendMessage(role, text, toolCalls = []) {
    const wrapper = document.createElement('div');
    wrapper.className = `msg msg--${role}`;

    const bubble = document.createElement('div');
    bubble.className = 'msg__bubble';
    bubble.textContent = text;
    wrapper.appendChild(bubble);

    if (Array.isArray(toolCalls) && toolCalls.length > 0) {
        for (const tc of toolCalls) {
            const trace = document.createElement('div');
            trace.className = 'tool-trace';
            trace.textContent = `Tool: ${tc.name}(${JSON.stringify(tc.args)}) → ${tc.status}`;
            wrapper.appendChild(trace);
        }
    }

    dom.chatFeed.appendChild(wrapper);
    dom.chatFeed.scrollTop = dom.chatFeed.scrollHeight;
}

async function handleChatSubmit(rawPrompt) {
    const cleanText = rawPrompt.trim();
    if (!cleanText) return;

    const subId = buildSubmissionId();
    const contextualPrompt = `[Contexto UI: Perfil=${state.role}, Celda=${subId}. Los datos son estimaciones históricas del periodo julio-agosto de 2024; no son alertas ni recomendaciones agrícolas.] ${cleanText}`;

    appendMessage('user', cleanText);
    dom.chatInput.value = '';
    dom.btnSendChat.disabled = true;

    const typing = document.createElement('div');
    typing.className = 'msg msg--assistant';
    typing.innerHTML = '<div class="msg__bubble">Consultando agente y tools del modelo...</div>';
    dom.chatFeed.appendChild(typing);
    dom.chatFeed.scrollTop = dom.chatFeed.scrollHeight;

    try {
        const reply = await sendChatMessage({
            threadId: state.threadId,
            message: contextualPrompt,
        });
        typing.remove();
        appendMessage('assistant', reply.answer, reply.tool_calls);
    } catch (err) {
        typing.remove();
        appendMessage(
            'assistant',
            `No pude contactar con agent-api (:8001). Detalle: ${err.message}. Verifica que GOOGLE_API_KEY y Supabase estén activos.`
        );
    } finally {
        dom.btnSendChat.disabled = false;
        dom.chatInput.focus();
    }
}

function exportSubmissionCsv() {
    if (!state.latestResponse?.predictions?.length) return;
    const header = 'id,RH,T,U,V\n';
    const lines = state.latestResponse.predictions.map(
        (p) => `${p.id},${p.RH},${p.T},${p.U},${p.V}`
    );
    const blob = new Blob([header + lines.join('\n')], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `submission_${buildSubmissionId().slice(0, 10)}.csv`;
    a.click();
    URL.revokeObjectURL(url);
}

function updateLegend(mode) {
    const legends = {
        T: {
            title: 'Temperatura (°C)',
            min: '-4 °C',
            mid: '10 °C',
            max: '24 °C',
            gradient: 'linear-gradient(90deg, #0f2b52 0%, #20709e 25%, #3bb8be 50%, #f0d271 75%, #e07746 100%)',
        },
        RH: {
            title: 'Humedad Relativa (%)',
            min: '0 %',
            mid: '50 %',
            max: '100 %',
            gradient: 'linear-gradient(90deg, #efe1c1 0%, #97d3cb 38%, #409eb7 68%, #265b91 100%)',
        },
        WIND: {
            title: 'Velocidad del Viento (m/s)',
            min: '0 m/s',
            mid: '6 m/s',
            max: '12 m/s',
            gradient: 'linear-gradient(90deg, #e0ece2 0%, #64c5b7 38%, #3681ad 70%, #6e5baa 100%)',
        },
    };
    const cfg = legends[mode] || legends.T;
    dom.legendTitle.textContent = cfg.title;
    dom.legendMin.textContent = cfg.min;
    dom.legendMid.textContent = cfg.mid;
    dom.legendMax.textContent = cfg.max;
    dom.legendBar.style.background = cfg.gradient;
}

function init() {
    applyTheme(state.theme);

    try {
        climateGrid = new CordilleraGridMap(
            document.getElementById('climate-grid-canvas'),
            (r, c) => syncCellSelection(r, c, true),
            state.theme
        );
    } catch {
        dom.inspectorCoords.textContent = `Fila ${state.row}, columna ${state.col}`;
        dom.inspectorElev.textContent = 'Vista de malla no disponible';
    }

    dom.threadLabel.textContent = `Hilo: ${state.threadId}`;
    dom.btnTheme.addEventListener('click', () => {
        applyTheme(state.theme === 'dark' ? 'light' : 'dark');
    });

    // Selector de perfil
    document.querySelectorAll('.role-btn').forEach((btn) => {
        btn.addEventListener('click', () => {
            document.querySelectorAll('.role-btn').forEach((b) => b.classList.remove('is-active'));
            btn.classList.add('is-active');
            state.role = btn.dataset.role;
            const cell = state.cellMap.get(`${state.row}_${state.col}`);
            if (cell) renderCellKPIs(cell);
        });
    });

    // Puntos de referencia y campos de la grilla
    dom.presetLocation.addEventListener('change', (e) => {
        const [r, c] = e.target.value.split(',').map(Number);
        syncCellSelection(r, c, false);
    });

    dom.inputRow.addEventListener('change', () => {
        syncCellSelection(Number(dom.inputRow.value), Number(dom.inputCol.value), false);
    });
    dom.inputCol.addEventListener('change', () => {
        syncCellSelection(Number(dom.inputRow.value), Number(dom.inputCol.value), false);
    });
    dom.inputDate.addEventListener('change', syncDateHourFromInputs);
    dom.inputHour.addEventListener('change', syncDateHourFromInputs);

    dom.predictionForm.addEventListener('submit', runPredictionRequest);
    dom.btnExportCsv.addEventListener('click', exportSubmissionCsv);

    // Selector de variable meteorológica
    document.querySelectorAll('.seg-btn').forEach((btn) => {
        btn.addEventListener('click', () => {
            document.querySelectorAll('.seg-btn').forEach((button) => {
                button.classList.remove('is-active');
                button.setAttribute('aria-pressed', 'false');
            });
            btn.classList.add('is-active');
            btn.setAttribute('aria-pressed', 'true');
            const mode = btn.dataset.var;
            if (climateGrid) climateGrid.setVariable(mode);
            updateLegend(mode);
        });
    });

    dom.btnToggleWind.addEventListener('click', () => {
        if (!climateGrid) return;
        const visible = climateGrid.toggleWindVectors();
        dom.btnToggleWind.textContent = `Flechas: ${visible ? 'ON' : 'OFF'}`;
        dom.btnToggleWind.setAttribute('aria-pressed', String(visible));
    });

    dom.btnFocusCell.addEventListener('click', () => {
        if (climateGrid) climateGrid.focusSelectedCell();
    });

    // Chat y prompts sugeridos
    dom.chatForm.addEventListener('submit', (e) => {
        e.preventDefault();
        handleChatSubmit(dom.chatInput.value);
    });

    document.querySelectorAll('.chip-btn').forEach((chip) => {
        chip.addEventListener('click', () => handleChatSubmit(chip.dataset.prompt));
    });

    dom.btnNewThread.addEventListener('click', () => {
        state.threadId = `ancash-${Math.random().toString(36).slice(2, 8)}`;
        dom.threadLabel.textContent = `Hilo: ${state.threadId}`;
        dom.chatFeed.innerHTML = '';
        appendMessage('assistant', `Nuevo hilo iniciado (${state.threadId}). Memoria limpia en Supabase.`);
    });

    // Recuperación de errores y ayuda
    dom.btnRetry.addEventListener('click', refreshHealth);
    dom.btnDemoFallback.addEventListener('click', () => {
        state.demoMode = true;
        dom.dataModeTitle.textContent = 'Modo de demostración';
        dom.dataModeDetail.textContent = 'Valores sintéticos para mostrar la interfaz · no son datos observados ni un pronóstico.';
        dom.errorBanner.classList.add('is-hidden');
        runPredictionRequest();
    });

    dom.btnHelp.addEventListener('click', () => dom.helpModal.showModal());
    dom.btnCloseHelp.addEventListener('click', () => dom.helpModal.close());

    // Arranque inicial
    refreshHealth();
    fetchModelMetadata()
        .then((meta) => {
            if (meta?.available_from) {
                dom.inputDate.min = meta.available_from.slice(0, 10);
                dom.inputDate.max = meta.available_to.slice(0, 10);
            }
            if (meta?.name && meta?.version) {
                dom.modelBadge.textContent = `${meta.grid?.rows ?? 70}×${meta.grid?.cols ?? 35} · v${meta.version}`;
                dom.modelSubtitle.textContent = `Estimación histórica · Cordillera Blanca, Áncash`;
            }
        })
        .catch(() => {});

    // Cargar malla inicial
    updateLegend('T');
    runPredictionRequest();
}

window.addEventListener('DOMContentLoaded', init);
