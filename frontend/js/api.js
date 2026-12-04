/**
 * Cliente HTTP desacoplado para model-api (FastAPI :8000) y agent-api (FastAPI :8001).
 * Usa las rutas proxy /api/model/* y /api/agent/* configuradas en Nginx para evitar problemas CORS.
 */

const MODEL_BASE = '/api/model';
const AGENT_BASE = '/api/agent';

async function extractErrorDetail(response, fallback) {
    let detail = `${fallback} (HTTP ${response.status})`;
    try {
        const body = await response.json();
        if (typeof body?.detail === 'string') {
            detail = body.detail;
        } else if (body?.detail?.message) {
            detail = body.detail.message;
        } else if (Array.isArray(body?.detail) && body.detail[0]?.msg) {
            detail = body.detail[0].msg;
        } else if (typeof body?.message === 'string') {
            detail = body.message;
        }
    } catch {
        // Mantener mensaje por defecto si la respuesta no contiene JSON.
    }
    return detail;
}

export async function checkSystemHealth() {
    const result = { model: false, agent: false, database: false };

    try {
        const resModel = await fetch(`${MODEL_BASE}/health`);
        if (resModel.ok) {
            const data = await resModel.json();
            result.model = data.status === 'ok';
            result.database = data.database === 'ok';
        }
    } catch {
        result.model = false;
    }

    try {
        const resAgent = await fetch(`${AGENT_BASE}/health`);
        if (resAgent.ok) {
            const data = await resAgent.json();
            result.agent = data.status === 'ok';
            if (data.database === 'ok') result.database = true;
        }
    } catch {
        result.agent = false;
    }

    return result;
}

export async function fetchModelMetadata() {
    const response = await fetch(`${MODEL_BASE}/v1/model`);
    if (!response.ok) {
        throw new Error(await extractErrorDetail(response, 'Error al consultar metadata del modelo'));
    }
    return response.json();
}
export async function fetchGridMetadata() {
    const response = await fetch(`${MODEL_BASE}/v1/grid`);
    if (!response.ok) {
        throw new Error(await extractErrorDetail(response, 'Error al cargar el relieve de la zona'));
    }
    return response.json();
}

export async function createPrediction({ validTimeIso, cells = null }) {
    const payload = { valid_times: [validTimeIso] };
    if (Array.isArray(cells) && cells.length > 0) {
        payload.cells = cells;
    }

    const response = await fetch(`${MODEL_BASE}/v1/predictions`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
    });

    if (!response.ok) {
        throw new Error(await extractErrorDetail(response, 'Error al generar predicción'));
    }

    return response.json();
}

export async function getPredictionById(predictionId) {
    const response = await fetch(`${MODEL_BASE}/v1/predictions/${encodeURIComponent(predictionId)}`);
    if (!response.ok) {
        throw new Error(await extractErrorDetail(response, `No se encontró la predicción ${predictionId}`));
    }
    return response.json();
}

export async function sendChatMessage({ threadId, message }) {
    const response = await fetch(`${AGENT_BASE}/v1/chat`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ thread_id: threadId, message }),
    });

    if (!response.ok) {
        throw new Error(await extractErrorDetail(response, 'El agente no pudo responder'));
    }

    return response.json();
}

