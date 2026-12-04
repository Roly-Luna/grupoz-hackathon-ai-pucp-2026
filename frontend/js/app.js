import {
    checkSystemHealth,
    createPrediction,
    fetchModelMetadata,
    fetchGridMetadata,
    getPredictionById,
    streamChatMessage,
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
    btnAnimateWind: document.getElementById('btn-animate-wind'),
    btnZoomIn: document.getElementById('btn-zoom-in'),
    btnZoomOut: document.getElementById('btn-zoom-out'),
    btnZoomReset: document.getElementById('btn-zoom-reset'),
    zoomLevel: document.getElementById('zoom-level'),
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

    if (!health.model) {
        dom.errorTitle.textContent = 'Model API (:8000) no disponible';
        dom.errorMessage.textContent = 'Verifica que Docker Compose y los servicios de inferencia estén disponibles.';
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
    if (!gridMetadata) return 'Relieve y coordenadas no disponibles · malla del modelo';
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
        const data = await createPrediction({ validTimeIso, cells });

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

    if (role === 'assistant') {
        const avatar = document.createElement('span');
        avatar.className = 'assistant-avatar';
        avatar.setAttribute('aria-hidden', 'true');
        avatar.innerHTML = '<svg viewBox="0 0 32 32" focusable="false"><path d="M4 24 12 12l4 6 4-7 8 13H4Z" fill="currentColor"/><path d="m24 5 .9 2.4L27 8.5l-2.1.9L24 12l-.9-2.6-2.1-.9 2.1-1.1L24 5Z" fill="#ffe29a"/></svg>';
        wrapper.appendChild(avatar);
    }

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
    const typingAvatar = document.createElement('span');
    typingAvatar.className = 'assistant-avatar';
    typingAvatar.setAttribute('aria-hidden', 'true');
    typingAvatar.innerHTML = '<svg viewBox="0 0 32 32" focusable="false"><path d="M4 24 12 12l4 6 4-7 8 13H4Z" fill="currentColor"/><path d="m24 5 .9 2.4L27 8.5l-2.1.9L24 12l-.9-2.6-2.1-.9 2.1-1.1L24 5Z" fill="#ffe29a"/></svg>';
    typing.appendChild(typingAvatar);
    const typingBubble = document.createElement('div');
    typingBubble.className = 'msg__bubble msg__bubble--typing';
    typingBubble.innerHTML = '<span></span><span></span><span></span><span class="sr-only">Preparando una respuesta clara…</span>';
    typing.appendChild(typingBubble);
    dom.chatFeed.appendChild(typing);
    dom.chatFeed.scrollTop = dom.chatFeed.scrollHeight;

    try {
        let streamed = null;
        let streamedBubble = null;
        /* Keep the thinking indicator visible until the first SSE token arrives. */
        const createStreamedMessage = () => {
            typing.remove();
            streamed = document.createElement('div');
        streamed.className = 'msg msg--assistant';
        const streamedAvatar = document.createElement('span');
        streamedAvatar.className = 'assistant-avatar';
        streamedAvatar.setAttribute('aria-hidden', 'true');
        streamedAvatar.innerHTML = '<svg viewBox="0 0 32 32" focusable="false"><path d="M4 24 12 12l4 6 4-7 8 13H4Z" fill="currentColor"/><path d="m24 5 .9 2.4L27 8.5l-2.1.9L24 12l-.9-2.6-2.1-.9 2.1-1.1L24 5Z" fill="#ffe29a"/></svg>';
        streamedBubble = document.createElement('div');
        streamedBubble.className = 'msg__bubble';
        streamed.append(streamedAvatar, streamedBubble);
        dom.chatFeed.appendChild(streamed);
        };
        const streamedText = [];
        const reply = await streamChatMessage({
            threadId: state.threadId,
            message: contextualPrompt,
            onToken: (token) => {
                if (!streamed) createStreamedMessage();
                streamedText.push(token);
                streamedBubble.replaceChildren();
                renderChatMarkdown(streamedBubble, streamedText.join(''));
                dom.chatFeed.scrollTop = dom.chatFeed.scrollHeight;
            },
        });
        if (!streamed) {
            typing.remove();
            appendMessage('assistant', reply.answer, reply.tool_calls);
            return;
        }
        streamedBubble.replaceChildren();
        renderChatMarkdown(streamedBubble, reply.answer);
        if (reply.tool_calls?.length) {
            const note = document.createElement('div');
            note.className = 'assistant-note';
            note.textContent = `Respuesta basada en ${new Set(reply.tool_calls.map((call) => call.name)).size === 1 ? 'una consulta al modelo' : 'consultas al modelo'}.`;
            streamed.appendChild(note);
        }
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

function asciiPdfText(value) {
    return String(value).normalize('NFKD').replace(/[\u0300-\u036f]/g, '').replace(/[^\x20-\x7E]/g, '?').replace(/[\\()]/g, '\\$&');
}

function dataUrlBytes(dataUrl) {
    const base64 = dataUrl.split(',')[1] || '';
    const raw = atob(base64);
    return Uint8Array.from(raw, (character) => character.charCodeAt(0));
}

function concatBytes(chunks) {
    const total = chunks.reduce((sum, chunk) => sum + chunk.length, 0);
    const output = new Uint8Array(total);
    let offset = 0;
    for (const chunk of chunks) {
        output.set(chunk, offset);
        offset += chunk.length;
    }
    return output;
}

function createPdfDocument({ gridJpeg, terrainJpeg, title, metadata }) {
    const encoder = new TextEncoder();
    const objects = [];
    const addTextObject = (text) => objects.push(encoder.encode(text));
    const addImageObject = (jpeg, width, height) => {
        const bytes = dataUrlBytes(jpeg);
        objects.push(concatBytes([
            encoder.encode(`<< /Type /XObject /Subtype /Image /Width ${width} /Height ${height} /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode /Length ${bytes.length} >>\nstream\n`),
            bytes,
            encoder.encode('\nendstream'),
        ]));
    };
    const gridImage = `data:image/jpeg;base64,${gridJpeg.split(',')[1]}`;
    const terrainImage = `data:image/jpeg;base64,${terrainJpeg.split(',')[1]}`;
    const gridSize = { width: dom.canvas2d.width, height: dom.canvas2d.height };
    const terrainSize = { width: dom.canvas3d.width, height: dom.canvas3d.height };

    addTextObject('<< /Type /Catalog /Pages 2 0 R >>');
    addTextObject('<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 >>');
    addTextObject('<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Resources << /Font << /F1 7 0 R >> /XObject << /Im1 5 0 R >> >> /Contents 8 0 R >>');
    addTextObject('<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Resources << /Font << /F1 7 0 R >> /XObject << /Im2 6 0 R >> >> /Contents 9 0 R >>');
    addImageObject(gridImage, gridSize.width, gridSize.height);
    addImageObject(terrainImage, terrainSize.width, terrainSize.height);
    addTextObject('<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>');

    const pageOne = [
        'q 520 0 0 290 38 350 cm /Im1 Do Q',
        'BT /F1 20 Tf 38 790 Td (' + asciiPdfText(title) + ') Tj ET',
        'BT /F1 11 Tf 38 765 Td (Clima Claro - exploracion historica de microclima andino) Tj ET',
        `BT /F1 10 Tf 38 735 Td (${asciiPdfText(metadata)}) Tj ET`,
        'BT /F1 11 Tf 38 315 Td (Grilla 2D: variable estimada sobre 70 x 35 celdas.) Tj ET',
    ].join('\n');
    const pageTwo = [
        'q 520 0 0 290 38 430 cm /Im2 Do Q',
        'BT /F1 18 Tf 38 790 Td (Relieve y campo climatico) Tj ET',
        'BT /F1 11 Tf 38 765 Td (La altura representa el DEM real; el color representa la variable seleccionada.) Tj ET',
        'BT /F1 10 Tf 38 395 Td (La grilla es historica y no es un pronostico, alerta ni medicion local.) Tj ET',
        'BT /F1 10 Tf 38 375 Td (Validar cualquier decision con observaciones y mediciones de campo.) Tj ET',
    ].join('\n');
    const streamObject = (content) => encoder.encode(`<< /Length ${content.length} >>\nstream\n${content}\nendstream`);
    objects.push(streamObject(pageOne), streamObject(pageTwo));

    const chunks = [encoder.encode('%PDF-1.4\n%\xE2\xE3\xCF\xD3\n')];
    const offsets = [0];
    let length = chunks[0].length;
    objects.forEach((object, index) => {
        const objectBytes = concatBytes([encoder.encode(`${index + 1} 0 obj\n`), object, encoder.encode('\nendobj\n')]);
        offsets.push(length);
        chunks.push(objectBytes);
        length += objectBytes.length;
    });
    const xrefOffset = length;
    const xref = [`xref\n0 ${objects.length + 1}\n0000000000 65535 f \n`];
    for (let index = 1; index < offsets.length; index += 1) xref.push(`${String(offsets[index]).padStart(10, '0')} 00000 n \n`);
    xref.push(`trailer\n<< /Size ${objects.length + 1} /Root 1 0 R >>\nstartxref\n${xrefOffset}\n%%EOF`);
    chunks.push(encoder.encode(xref.join('')));
    return new Blob([concatBytes(chunks)], { type: 'application/pdf' });
}

async function downloadDecisionPdf() {
    const predictions = state.latestResponse?.predictions;
    if (!predictions?.length) return;
    const button = dom.btnExportReport;
    const previousLabel = button.textContent;
    button.disabled = true;
    button.textContent = 'Generando PDF…';
    const originalView = activeView;
    try {
        const gridJpeg = dom.canvas2d.toDataURL('image/jpeg', 0.92);
        setActiveView('3d');
        await new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve)));
        const terrainJpeg = dom.canvas3d.toDataURL('image/jpeg', 0.92);
        const filename = `clima-claro-informe-${state.date}_${state.hour}utc.pdf`;
        const date = new Date(`${state.date}T${state.hour}:00:00Z`);
        const localDate = new Intl.DateTimeFormat('es-PE', { dateStyle: 'long', timeStyle: 'short', timeZone: 'America/Lima' }).format(date);
        const pdf = createPdfDocument({
            gridJpeg,
            terrainJpeg,
            title: `Clima Claro - Informe ${state.date} ${state.hour}:00 UTC`,
            metadata: `${localDate} - modelo ${state.latestResponse.model?.name || 'Clima Claro'} ${state.latestResponse.model?.version || ''}`,
        });
        const url = URL.createObjectURL(pdf);
        const link = document.createElement('a');
        link.href = url;
        link.download = filename;
        link.click();
        setTimeout(() => URL.revokeObjectURL(url), 1000);
        appendMessage('assistant', `Descarga iniciada: ${filename}`);
    } catch (error) {
        appendMessage('assistant', `No se pudo generar el PDF. Puedes reintentar: ${error.message}`);
    } finally {
        if (originalView !== '3d') setActiveView(originalView);
        button.disabled = false;
        button.textContent = previousLabel;
    }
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
    const reportWindow = window.open('', '_blank');
    if (!reportWindow) {
        appendMessage('assistant', 'El navegador bloqueó el informe. Permite ventanas emergentes para esta página y vuelve a pulsar “Informe PDF”.');
        return;
    }
    reportWindow.opener = null;

    const escapeHtml = (value) => String(value).replace(/[&<>"']/g, (character) => ({
        '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;',
    })[character]);
    const gridImage = dom.canvas2d.toDataURL('image/png');
    const originalView = activeView;
    let surfaceImage = '';
    try {
        setActiveView('3d');
        await new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve)));
        surfaceImage = dom.canvas3d.toDataURL('image/png');
    } catch (error) {
        if (originalView !== '3d') setActiveView(originalView);
        reportWindow.close();
        appendMessage('assistant', `No se pudo preparar la vista 3D para el informe: ${error.message}`);
        return;
    }
    if (originalView !== '3d') setActiveView(originalView);
    const modelName = escapeHtml(state.latestResponse.model?.name ?? 'Clima Claro');
    const modelVersion = escapeHtml(state.latestResponse.model?.version ?? '');
    const metricCard = (label, summary, unit) => `<article class="metric"><span>${label}</span><strong>${summary.mean.toFixed(1)} ${unit}</strong><small>mín. ${summary.min.toFixed(1)} · máx. ${summary.max.toFixed(1)}</small></article>`;
    const selectedCell = cell ? `<section class="selected"><h2>Celda seleccionada</h2><p>Fila ${state.row}, columna ${state.col}${gridMetadata?.latitudes?.[state.row] != null ? ` · ${gridMetadata.latitudes[state.row].toFixed(3)}°, ${gridMetadata.longitudes[state.col].toFixed(3)}° · ${gridMetadata.elevation_m[state.row][state.col].toFixed(0)} m s. n. m.` : ''}</p><p><b>${(cell.T - 273.15).toFixed(1)} °C</b> temperatura · <b>${cell.RH.toFixed(1)} %</b> humedad · <b>${Math.hypot(cell.U, cell.V).toFixed(1)} m/s</b> viento</p></section>` : '';
    const scopeText = selectedOnly
        ? 'Lectura de una celda de la malla. Estos valores no describen toda la Cordillera Blanca.'
        : 'Resumen estadístico de las 2,450 celdas de la malla de estimación (~3 km).';
    const title = `Clima Claro — Informe ${state.date.replaceAll('-', '')}_${state.hour}UTC`;
    const html = `<!doctype html><html lang="es"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>${title}</title><style>
        @page{size:A4;margin:15mm}*{box-sizing:border-box}body{margin:0;background:#fff;color:#172d30;font:11pt/1.5 Arial,Helvetica,sans-serif}.report{max-width:180mm;margin:0 auto}.hero{background:#123e45;color:#fff;padding:22px 26px;border-radius:14px}.brand{font-size:12px;font-weight:700;letter-spacing:.18em;color:#8be0ce}.hero h1{font-size:26px;line-height:1.15;margin:10px 0 6px}.hero p{margin:0;color:#d9eeeb}.meta{display:flex;justify-content:space-between;gap:16px;padding:13px 2px;border-bottom:1px solid #dce5e1;color:#52696a;font-size:9.5pt}.notice{margin:16px 0;padding:12px 15px;border-radius:9px;background:#fff4df;border-left:4px solid #d88a35;color:#694a22}.section-title{font-size:15px;margin:20px 0 10px}.metrics{display:grid;grid-template-columns:repeat(3,1fr);gap:10px}.metric{padding:14px;border:1px solid #dce5e1;border-radius:10px;background:#f5f7f3}.metric span,.metric small{display:block;color:#587071}.metric strong{display:block;font-size:18px;margin:4px 0}.visual{margin:14px 0 4px;border:1px solid #dce5e1;border-radius:10px;overflow:hidden;text-align:center;break-inside:avoid}.visual img{display:block;width:100%;height:205px;object-fit:contain;background:#f4f6f2}.visual figcaption{padding:7px;color:#587071;font-size:9pt}.selected{padding:13px 16px;border-left:4px solid #168d83;background:#eef6f2;border-radius:5px}.selected h2{margin:0 0 6px;font-size:14px}.selected p{margin:4px 0}.guidance{margin-top:15px}.guidance li{margin:5px 0}.footer{margin-top:24px;padding-top:10px;border-top:1px solid #dce5e1;color:#607577;font-size:8.5pt}.actions{margin:18px 0;text-align:center}.actions button{padding:10px 18px;border:0;border-radius:8px;background:#087f78;color:white;font-weight:700;font-size:11pt;cursor:pointer}@media print{.actions{display:none}.hero,.notice,.selected,.metric{-webkit-print-color-adjust:exact;print-color-adjust:exact}.visual img{height:190px}}
        </style></head><body><main class="report"><header class="hero"><div class="brand">SALLQA · CORDILLERA BLANCA</div><h1>Informe de exploración climática</h1><p>Una lectura clara de la estimación para Áncash</p></header><div class="meta"><span>${escapeHtml(localDate)} · hora Perú (UTC−5)</span><span>${escapeHtml(state.date)} · ${escapeHtml(state.hour)}:00 UTC</span></div><div class="notice"><b>Exploración histórica:</b> datos del periodo de evaluación 2024. No es un pronóstico en tiempo real ni una alerta.</div><h2 class="section-title">Resumen de ${selectedOnly ? 'la celda consultada' : 'la zona modelada'}</h2><p>${scopeText}</p><div class="metrics">${metricCard('Temperatura', stats.temp, '°C')}${metricCard('Humedad relativa', stats.rh, '%')}${metricCard('Viento resultante', stats.wind, 'm/s')}</div>${selectedCell}<figure class="visual"><img src="${gridImage}" alt="Malla 2D de ${activeVariable === 'T' ? 'temperatura' : activeVariable === 'RH' ? 'humedad' : 'viento'} para la Cordillera Blanca"><figcaption>Vista 2D de la variable estimada sobre la grilla 70 × 35.</figcaption></figure><figure class="visual"><img src="${surfaceImage}" alt="Superficie 3D de ${activeVariable === 'T' ? 'temperatura' : activeVariable === 'RH' ? 'humedad' : 'viento'} para la Cordillera Blanca"><figcaption>${gridMetadata ? 'Vista 3D con elevación del modelo digital del terreno.' : 'Superficie 3D: la altura representa el valor de la variable; no es elevación del terreno.'}</figcaption></figure><h2 class="section-title">Cómo usar esta información</h2><ul class="guidance"><li>Compara las diferencias entre celdas para identificar zonas que merecen observación.</li><li>Confirma cualquier decisión operativa con estaciones, observaciones locales y asesoría técnica.</li><li>La grilla representa celdas del modelo de aproximadamente 3 km; no identifica parcelas ni usa umbrales validados por cultivo.</li></ul><footer class="footer">Modelo ${modelName} ${modelVersion} · Downscaling GFS → WRF 3 km · Proyecto de investigación IA-PUCP. Este material es informativo y no reemplaza mediciones meteorológicas locales.</footer><div class="actions"><button onclick="window.print()">Imprimir o guardar como PDF</button></div></main></body></html>`;
    reportWindow.document.open();
    reportWindow.document.write(html.replace('SALLQA · CORDILLERA BLANCA', 'CLIMA CLARO · CORDILLERA BLANCA'));
    reportWindow.document.close();
    reportWindow.setTimeout(() => reportWindow.print(), 450);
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
    const hasTerrain = Boolean(gridMetadata);
    dom.mapTitle.textContent = is3d
        ? (hasTerrain ? 'Relieve 3D · terreno real' : 'Superficie 3D · campo estimado')
        : 'Grilla de estimaciones';
    dom.mapHint.textContent = is3d
        ? (hasTerrain
            ? 'Altura = relieve del DEM · arrastra para girar, rueda para acercar'
            : 'Altura = valor de la variable · sin DEM · arrastra para girar, rueda para acercar')
        : 'Selecciona una celda para explorarla';
    dom.btnToggleWind.disabled = is3d;
    dom.legendTitle.textContent = is3d
        ? `${dom.legendTitle.textContent.replace(/ · (relieve real|superficie 3D)$/, '')} · ${hasTerrain ? 'relieve real' : 'superficie 3D'}`
        : dom.legendTitle.textContent.replace(/ · (relieve real|superficie 3D)$/, '');
    dom.canvas3d.setAttribute('aria-label', hasTerrain
        ? 'Relieve 3D con elevación del modelo digital del terreno. Arrastra para girar y usa la rueda para acercar.'
        : 'Superficie 3D del campo estimado. La altura representa el valor de la variable, no la elevación del terreno.');
    if (is3d && !terrain3d) {
        terrain3d = new CordilleraTerrain3D(dom.canvas3d, gridMetadata, state.theme, (row, col) => syncCellSelection(row, col, true));
        terrain3d.setVariable(activeVariable);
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

    const updateZoomLabel = () => {
        if (climateGrid && dom.zoomLevel) dom.zoomLevel.textContent = `${Math.round(climateGrid.zoom * 100)}%`;
    };
    dom.btnZoomIn.addEventListener('click', () => { climateGrid?.setZoom(climateGrid.zoom + 0.25); updateZoomLabel(); });
    dom.btnZoomOut.addEventListener('click', () => { climateGrid?.setZoom(climateGrid.zoom - 0.25); updateZoomLabel(); });
    dom.btnZoomReset.addEventListener('click', () => { climateGrid?.resetZoom(); updateZoomLabel(); });
    dom.btnAnimateWind.addEventListener('click', () => {
        if (!climateGrid || activeView !== '2d') return;
        const enabled = climateGrid.toggleWindAnimation();
        dom.btnAnimateWind.textContent = `Flujo: ${enabled ? 'ON' : 'OFF'}`;
        dom.btnAnimateWind.setAttribute('aria-pressed', String(enabled));
        if (enabled && !climateGrid.showVectors) {
            dom.btnToggleWind.textContent = 'Flechas: ON';
            dom.btnToggleWind.setAttribute('aria-pressed', 'true');
        }
    });

    dom.btnFocusCell.addEventListener('click', () => {
        if (activeView === '2d' && climateGrid) climateGrid.focusSelectedCell();
        if (activeView === '3d' && terrain3d) terrain3d.focusSelectedCell(state.row, state.col);
    });
    dom.btnView2d.addEventListener('click', () => setActiveView('2d'));
    dom.btnView3d.addEventListener('click', () => {
        try {
            setActiveView('3d');
        } catch (error) {
            dom.btnView3d.disabled = true;
            dom.btnView3d.title = 'WebGL no está disponible en este navegador';
            appendMessage('assistant', `No se pudo activar la vista 3D en este navegador: ${error.message}`);
        }
    });
    dom.btnExportReport.addEventListener('click', downloadDecisionPdf);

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

    dom.btnHelp.addEventListener('click', () => dom.helpModal.showModal());
    dom.btnCloseHelp.addEventListener('click', () => dom.helpModal.close());

    // Arranque inicial
    refreshHealth();
    Promise.allSettled([fetchModelMetadata(), fetchGridMetadata()]).then(([modelResult, gridResult]) => {
        if (modelResult.status === 'fulfilled') {
            const meta = modelResult.value;
            if (meta?.available_from) {
                dom.inputDate.min = meta.available_from.slice(0, 10);
                dom.inputDate.max = meta.available_to.slice(0, 10);
            }
            if (meta?.name && meta?.version) {
                dom.modelBadge.textContent = `${meta.grid?.rows ?? 70}×${meta.grid?.cols ?? 35} · v${meta.version}`;
                dom.modelSubtitle.textContent = 'Estimación histórica · Cordillera Blanca, Áncash';
            }
        }
        if (gridResult.status === 'fulfilled') {
            gridMetadata = gridResult.value;
            if (terrain3d && !terrain3d.hasTerrain) terrain3d.updateTerrainMetadata(gridMetadata);
            if (activeView === '3d') setActiveView('3d');
        } else {
            gridMetadata = null;
            dom.inspectorElev.textContent = 'DEM no disponible · vista 3D usa la variable estimada';
            dom.btnView3d.title = 'Ver superficie 3D de la variable estimada (sin relieve real)';
        }
        syncGridLocation();
    });

    // Cargar malla inicial
    updateLegend('T');
    runPredictionRequest();
}

window.addEventListener('DOMContentLoaded', init);
