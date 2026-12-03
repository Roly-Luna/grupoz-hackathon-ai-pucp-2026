import {
    buildFallbackPrediction,
    checkSystemHealth,
    createPrediction,
    fetchModelMetadata,
    fetchGridMetadata,
    getPredictionById,
    sendChatMessage,
} from './api.js';
import { CordilleraGridMap } from './climate-grid.js';
import { CordilleraTerrain3D } from './terrain-3d.js';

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
    btnView2d: document.getElementById('btn-view-2d'),
    btnView3d: document.getElementById('btn-view-3d'),
    btnExportReport: document.getElementById('btn-export-report'),
    canvas2d: document.getElementById('climate-grid-canvas'),
    canvas3d: document.getElementById('terrain-3d-canvas'),
    mapTitle: document.getElementById('map-title'),
    mapHint: document.getElementById('map-hint'),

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
let terrain3d = null;
let gridMetadata = null;
let activeView = '2d';
let activeVariable = 'T';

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
    if (terrain3d) terrain3d.setTheme(state.theme);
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
        dom.inspectorElev.textContent = formatCellLocation(state.row, state.col);
        if (!fromMap) climateGrid.selectCell(state.row, state.col);
    }
    if (terrain3d) terrain3d.focusSelectedCell(state.row, state.col);

    const cell = state.cellMap.get(`${state.row}_${state.col}`);
    if (cell) {
        renderCellKPIs(cell);
    }
}

function formatCellLocation(row, col) {
    if (!gridMetadata) return 'Coordenadas y relieve: cargando datos del terreno';
    const lat = gridMetadata.latitudes?.[row];
    const lon = gridMetadata.longitudes?.[col];
    const elevation = gridMetadata.elevation_m?.[row]?.[col];
    if (![lat, lon, elevation].every(Number.isFinite)) return 'Coordenadas no disponibles';
    return `${elevation.toFixed(0)} m · ${lat.toFixed(3)}°, ${lon.toFixed(3)}°`;
}

function syncGridLocation() {
    dom.inspectorElev.textContent = formatCellLocation(state.row, state.col);
    if (terrain3d && activeView === '3d') terrain3d.focusSelectedCell(state.row, state.col);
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
    if (terrain3d) terrain3d.updatePredictions(data.predictions);

    const activeCell = state.cellMap.get(`${state.row}_${state.col}`) || data.predictions[0];
    if (activeCell) {
        syncCellSelection(activeCell.row, activeCell.col, false);
        renderCellKPIs(activeCell);
    }

    dom.btnExportCsv.disabled = false;
    dom.btnExportReport.disabled = false;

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

function renderInlineMarkdown(parent, text) {
    const pattern = /(\*\*([^*]+)\*\*|`([^`]+)`|\[([^\]]+)\]\((https?:\/\/[^\s)]+)\))/g;
    let cursor = 0;
    for (const match of text.matchAll(pattern)) {
        parent.append(document.createTextNode(text.slice(cursor, match.index)));
        if (match[2]) {
            const strong = document.createElement('strong');
            strong.textContent = match[2];
            parent.append(strong);
        } else if (match[3]) {
            const code = document.createElement('code');
            code.textContent = match[3];
            parent.append(code);
        } else {
            const link = document.createElement('a');
            link.href = match[5];
            link.target = '_blank';
            link.rel = 'noopener noreferrer';
            link.textContent = match[4];
            parent.append(link);
        }
        cursor = match.index + match[0].length;
    }
    parent.append(document.createTextNode(text.slice(cursor)));
}

function renderChatMarkdown(container, text) {
    const lines = String(text ?? '').replace(/\r/g, '').split('\n');
    let paragraph = [];
    let list = null;
    const flushParagraph = () => {
        if (!paragraph.length) return;
        const p = document.createElement('p');
        renderInlineMarkdown(p, paragraph.join(' '));
        container.append(p);
        paragraph = [];
    };
    const closeList = () => {
        if (list) container.append(list);
        list = null;
    };
    for (const line of lines) {
        const trimmed = line.trim();
        const item = trimmed.match(/^[-*]\s+(.+)$/);
        const heading = trimmed.match(/^#{1,3}\s+(.+)$/);
        if (!trimmed) {
            flushParagraph();
            closeList();
        } else if (item) {
            flushParagraph();
            if (!list) list = document.createElement('ul');
            const li = document.createElement('li');
            renderInlineMarkdown(li, item[1]);
            list.append(li);
        } else if (heading) {
            flushParagraph();
            closeList();
            const title = document.createElement('strong');
            title.className = 'msg__heading';
            renderInlineMarkdown(title, heading[1]);
            container.append(title);
        } else {
            closeList();
            paragraph.push(trimmed);
        }
    }
    flushParagraph();
    closeList();
}

function appendMessage(role, text, toolCalls = []) {
    const wrapper = document.createElement('div');
    wrapper.className = `msg msg--${role}`;

    const bubble = document.createElement('div');
    bubble.className = 'msg__bubble';
    if (role === 'assistant') renderChatMarkdown(bubble, text);
    else bubble.textContent = text;
    wrapper.appendChild(bubble);

    if (Array.isArray(toolCalls) && toolCalls.length > 0) {
        const usedTools = new Set(toolCalls.map((call) => call.name));
        const note = document.createElement('div');
        note.className = 'assistant-note';
        note.textContent = `Respuesta basada en ${usedTools.size === 1 ? 'una consulta al modelo' : 'consultas al modelo'}.`;
        wrapper.appendChild(note);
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
    const typingBubble = document.createElement('div');
    typingBubble.className = 'msg__bubble msg__bubble--typing';
    typingBubble.innerHTML = '<span></span><span></span><span></span><span class="sr-only">Preparando una respuesta clara…</span>';
    typing.appendChild(typingBubble);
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

async function exportDecisionReport() {
    const predictions = state.latestResponse?.predictions;
    if (!predictions?.length) return;

    const selectedOnly = predictions.length < 2450;
    const scope = selectedOnly
        ? [state.cellMap.get(`${state.row}_${state.col}`)].filter(Boolean)
        : predictions;
    const temperatures = scope.map((cell) => cell.T - 273.15);
    const humidity = scope.map((cell) => cell.RH);
    const winds = scope.map((cell) => Math.hypot(cell.U, cell.V));
    if (!scope.length) return;
    const summarize = (values) => ({
        min: Math.min(...values),
        mean: values.reduce((sum, value) => sum + value, 0) / values.length,
        max: Math.max(...values),
    });
    const stats = { temp: summarize(temperatures), rh: summarize(humidity), wind: summarize(winds) };
    const cell = state.cellMap.get(`${state.row}_${state.col}`);
    const date = new Date(`${state.date}T${state.hour}:00:00Z`);
    const localDate = new Intl.DateTimeFormat('es-PE', {
        dateStyle: 'long', timeStyle: 'short', timeZone: 'America/Lima',
    }).format(date);
    const download = (blob) => {
        const url = URL.createObjectURL(blob);
        const link = document.createElement('a');
        link.href = url;
        link.download = `SALLQA_informe_${state.date.replaceAll('-', '')}_${state.hour}UTC.pdf`;
        link.click();
        window.setTimeout(() => URL.revokeObjectURL(url), 1000);
    };

    // PDF 1.4 autocontenido, con una fuente Unicode CID para conservar tildes.
    const escapePdf = (value) => {
        const bytes = [0xfe, 0xff];
        for (const char of String(value)) {
            const code = char.codePointAt(0);
            if (code <= 0xffff) bytes.push(code >> 8, code & 0xff);
            else {
                const point = code - 0x10000;
                const high = 0xd800 + (point >> 10);
                const low = 0xdc00 + (point & 0x3ff);
                bytes.push(high >> 8, high & 0xff, low >> 8, low & 0xff);
            }
        }
        return `<${bytes.map((byte) => byte.toString(16).padStart(2, '0')).join('')}>`;
    };
    const lines = [
        ['SALLQA · Informe de exploración climática', 20, true],
        [`Cordillera Blanca, Áncash · ${localDate} (hora Perú)`, 10, false],
        [`Periodo del conjunto: ${state.date} ${state.hour}:00 UTC · modelo ${state.latestResponse.model?.name ?? 'SALLQA'} ${state.latestResponse.model?.version ?? ''}`, 9, false],
        [`Cobertura: ${selectedOnly ? 'solo celda seleccionada; los rangos de abajo no representan toda la zona' : 'grilla completa de 70 × 35 celdas'}.`, 10, true],
        ['', 8, false],
        ['Lectura rápida de la grilla', 14, true],
        [`Temperatura · min ${stats.temp.min.toFixed(1)} °C · promedio ${stats.temp.mean.toFixed(1)} °C · max ${stats.temp.max.toFixed(1)} °C`, 10, false],
        [`Humedad relativa · min ${stats.rh.min.toFixed(1)} % · promedio ${stats.rh.mean.toFixed(1)} % · max ${stats.rh.max.toFixed(1)} %`, 10, false],
        [`Viento resultante · min ${stats.wind.min.toFixed(1)} m/s · promedio ${stats.wind.mean.toFixed(1)} m/s · max ${stats.wind.max.toFixed(1)} m/s`, 10, false],
        ...(cell ? [
            ['', 6, false],
            [`Celda seleccionada · fila ${state.row}, columna ${state.col}`, 12, true],
            [`Temperatura ${((cell.T - 273.15)).toFixed(1)} °C · humedad ${cell.RH.toFixed(1)} % · viento ${Math.hypot(cell.U, cell.V).toFixed(1)} m/s`, 10, false],
            [formatCellLocation(state.row, state.col), 9, false],
        ] : []),
        ['', 8, false],
        ['¿Qué aporta esta vista?', 14, true],
        [selectedOnly ? 'Esta lectura resume una sola celda. Ejecuta la consulta para toda la grilla si necesitas comparar la variación espacial.' : 'La grilla revela diferencias espaciales que quedan ocultas en un pronóstico global de aproximadamente 27 km.', 10, false],
        ['Usa estos valores para explorar y priorizar preguntas de campo; confirma cualquier decisión con observaciones locales.', 10, false],
        ['', 7, false],
        ['Alcance y cautela', 14, true],
        ['Son estimaciones históricas del periodo de evaluación 2024, no un pronóstico en tiempo real ni una alerta.', 10, false],
        ['La malla representa celdas del modelo de ~3 km; no identifica parcelas ni incorpora umbrales validados por cultivo.', 10, false],
        ['Fuente: modelo de downscaling SALLQA (GFS → WRF 3 km), datos del proyecto de investigación IA-PUCP.', 9, false],
    ];
    let y = 780;
    const commands = ['BT /F2 22 Tf 0.04 0.28 0.30 rg 1 0 0 1 48 800 Tm (SALLQA) Tj ET'];
    for (const [text, size, bold] of lines) {
        if (!text) { y -= Number(size); continue; }
        if (y < 48) break;
        commands.push(`BT /${bold ? 'F2' : 'F1'} ${size} Tf 0.08 0.14 0.16 rg 1 0 0 1 48 ${y} Tm ${escapePdf(text)} Tj ET`);
        y -= Number(size) + (bold ? 9 : 7);
    }
    commands.push('0.2 0.55 0.52 RG 1 w 48 38 m 547 38 l S');
    commands.push(`BT /F1 8 Tf 0.25 0.32 0.34 rg 1 0 0 1 48 24 Tm ${escapePdf('SALLQA · Exploración informativa · No reemplaza una fuente meteorológica operativa')} Tj ET`);
    const stream = commands.join('\n');
    const streamBytes = new TextEncoder().encode(stream);
    const objects = [
        '<< /Type /Catalog /Pages 2 0 R >>',
        '<< /Type /Pages /Kids [3 0 R] /Count 1 >>',
        '<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Resources << /Font << /F1 4 0 R /F2 5 0 R >> >> /Contents 6 0 R >>',
        '<< /Type /Font /Subtype /Type0 /BaseFont /STSong-Light /Encoding /UniGB-UCS2-H /DescendantFonts [7 0 R] >>',
        '<< /Type /Font /Subtype /Type0 /BaseFont /STSong-Light /Encoding /UniGB-UCS2-H /DescendantFonts [7 0 R] >>',
        `<< /Length ${streamBytes.length} >>\nstream\n${stream}\nendstream`,
        '<< /Type /Font /Subtype /CIDFontType0 /BaseFont /STSong-Light /CIDSystemInfo << /Registry (Adobe) /Ordering (GB1) /Supplement 2 >> >>',
    ];
    const chunks = [new TextEncoder().encode('%PDF-1.4\n')];
    const offsets = [0];
    let byteOffset = chunks[0].length;
    objects.forEach((object, index) => {
        offsets.push(byteOffset);
        const chunk = new TextEncoder().encode(`${index + 1} 0 obj\n${object}\nendobj\n`);
        chunks.push(chunk);
        byteOffset += chunk.length;
    });
    const xref = byteOffset;
    const index = [`xref\n0 ${objects.length + 1}\n0000000000 65535 f \n`];
    offsets.slice(1).forEach((offset) => { index.push(`${String(offset).padStart(10, '0')} 00000 n \n`); });
    index.push(`trailer\n<< /Size ${objects.length + 1} /Root 1 0 R >>\nstartxref\n${xref}\n%%EOF`);
    chunks.push(new TextEncoder().encode(index.join('')));
    download(new Blob(chunks, { type: 'application/pdf' }));
}

function setActiveView(view) {
    activeView = view;
    const is3d = view === '3d';
    dom.canvas2d.classList.toggle('is-hidden', is3d);
    dom.canvas3d.classList.toggle('is-hidden', !is3d);
    dom.btnView2d.classList.toggle('is-active', !is3d);
    dom.btnView3d.classList.toggle('is-active', is3d);
    dom.btnView2d.setAttribute('aria-pressed', String(!is3d));
    dom.btnView3d.setAttribute('aria-pressed', String(is3d));
    dom.mapTitle.textContent = is3d ? 'Relieve 3D · modelo digital de elevación' : 'Grilla de estimaciones';
    dom.mapHint.textContent = is3d
        ? 'Relieve real de la zona · arrastra para girar, rueda para acercar'
        : 'Selecciona una celda para explorarla';
    dom.btnToggleWind.disabled = is3d;
    dom.legendTitle.textContent = is3d
        ? `${dom.legendTitle.textContent.replace(' · relieve real', '')} · relieve real`
        : dom.legendTitle.textContent.replace(' · relieve real', '');
    if (is3d && !terrain3d && gridMetadata) {
        terrain3d = new CordilleraTerrain3D(dom.canvas3d, gridMetadata, state.theme, (row, col) => syncCellSelection(row, col, true));
        if (state.latestResponse) terrain3d.updatePredictions(state.latestResponse.predictions);
    }
    if (terrain3d && is3d) terrain3d.resize();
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
            activeVariable = mode;
            if (climateGrid) climateGrid.setVariable(mode);
            if (terrain3d) terrain3d.setVariable(mode);
            updateLegend(mode);
        });
    });

    dom.btnToggleWind.addEventListener('click', () => {
        if (!climateGrid || activeView !== '2d') return;
        const visible = climateGrid.toggleWindVectors();
        dom.btnToggleWind.textContent = `Flechas: ${visible ? 'ON' : 'OFF'}`;
        dom.btnToggleWind.setAttribute('aria-pressed', String(visible));
    });

    dom.btnFocusCell.addEventListener('click', () => {
        if (activeView === '2d' && climateGrid) climateGrid.focusSelectedCell();
        if (activeView === '3d' && terrain3d) terrain3d.focusSelectedCell(state.row, state.col);
    });
    dom.btnView2d.addEventListener('click', () => setActiveView('2d'));
    dom.btnView3d.addEventListener('click', () => {
        if (!gridMetadata) {
            appendMessage('assistant', 'El relieve real todavía no está disponible. Verifica que los artefactos del modelo estén montados en Docker.');
            return;
        }
        try {
            setActiveView('3d');
        } catch (error) {
            dom.btnView3d.disabled = true;
            dom.btnView3d.title = 'WebGL no está disponible en este navegador';
            appendMessage('assistant', `No se pudo activar la vista 3D en este navegador: ${error.message}`);
        }
    });
    dom.btnExportReport.addEventListener('click', exportDecisionReport);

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
        appendMessage('assistant', 'Empezamos una conversación nueva. ¿Qué te gustaría entender de esta estimación?');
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
    Promise.all([fetchModelMetadata(), fetchGridMetadata()])
        .then(([meta, grid]) => {
            gridMetadata = grid;
            syncGridLocation();
            if (meta?.available_from) {
                dom.inputDate.min = meta.available_from.slice(0, 10);
                dom.inputDate.max = meta.available_to.slice(0, 10);
            }
            if (meta?.name && meta?.version) {
                dom.modelBadge.textContent = `${meta.grid?.rows ?? 70}×${meta.grid?.cols ?? 35} · v${meta.version}`;
                dom.modelSubtitle.textContent = `Estimación histórica · Cordillera Blanca, Áncash`;
            }
        })
        .catch(() => {
            dom.inspectorElev.textContent = 'Relieve y coordenadas no disponibles';
            dom.btnView3d.disabled = true;
            dom.btnView3d.title = 'El modelo debe tener el archivo static.npz';
        });

    // Cargar malla inicial
    updateLegend('T');
    runPredictionRequest();
}

window.addEventListener('DOMContentLoaded', init);
