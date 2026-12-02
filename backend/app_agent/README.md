# app: API del agente

API REST (FastAPI) con un único agente conversacional. Usa [deepagents](https://github.com/langchain-ai/deepagents) y un LLM configurable (por defecto Gemini). El agente responde preguntas sobre el reto de downscaling y, cuando hacen falta valores, llama a la API del modelo ([app_modelo](../app_modelo/README.md)) a través de sus tools.

Todo el estado se guarda en Supabase, nada en local:
- la **memoria** del agente, es decir, los checkpoints de LangGraph por `thread_id`;
- el **log de conversaciones**, con los resultados de las tools.

## Endpoints

| Método | Ruta | Descripción |
|---|---|---|
| `POST` | `/v1/chat` | Envía un mensaje en lenguaje natural dentro de un hilo y devuelve la respuesta del agente. |
| `GET` | `/health` | Estado del servicio, de Supabase y de la API del modelo. |

La documentación interactiva está en `http://localhost:8001/docs`.

### `POST /v1/chat`

Request:

```json
{"thread_id": "user-42", "message": "¿Qué temperatura predice el modelo para 2024070212_10_20?"}
```

| Campo | Regla |
|---|---|
| `thread_id` | De 1 a 128 caracteres `[A-Za-z0-9_.:-]`. Identifica la conversación: si se reutiliza, el agente recuerda los mensajes anteriores. |
| `message` | De 1 a 4000 caracteres. |

Response (200):

```json
{
  "message_id": 12,
  "thread_id": "user-42",
  "created_at": "2026-11-26T22:00:00Z",
  "model": "google_genai:gemini-3.6-flash",
  "answer": "El modelo predice T = 275.52 K (2.37 °C) …",
  "tool_calls": [
    {"name": "get_predictions_from_model", "args": {"submission_id": "2024070212_10_20"},
     "result": {"id": "2024070212_10_20", "RH": 71.3123, "T": 275.5184, "U": -3.6398, "V": -2.5055},
     "status": "success"}
  ],
  "latency_ms": 3120.5
}
```

**Errores:**
- 422: el body es inválido.
- 502: el LLM falló. El detalle queda en los logs del servicio.

## Tools

Están en [tools/tool_model_pretrained.py](tools/tool_model_pretrained.py) y se registran en [tools/tools.py](tools/tools.py).

| Tool | Llama a | Para qué |
|---|---|---|
| `get_predictions_from_model(submission_id)` | `POST {MODEL_API_URL}/v1/predictions` | Obtiene RH, T, U y V de un id `YYYYMMDDHH_row_col`. |
| `get_model_info()` | `GET {MODEL_API_URL}/v1/model` | Consulta las fechas y horas disponibles, la malla y las unidades. |

Si la API del modelo rechaza el pedido (por ejemplo, una hora fuera del período) o no responde, la tool devuelve `{"error": ...}` y el agente se lo explica al usuario. El system prompt está en [agent/prompt.yaml](agent/prompt.yaml): le pide usar las tools en lugar de inventar números, dar T también en °C y responder en el idioma del usuario.

Para agregar una tool, escribe una función con type hints y un docstring claro y añádela a `TOOLS`.

## Flujo de un mensaje

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant API as Agent API (FastAPI)
    participant Agent as Deep agent (LangGraph)
    participant CP as Supabase: checkpoints
    participant LLM as LLM (AGENT_MODEL)
    participant Tool as Model tools
    participant Model as Model API (app_modelo)
    participant Log as Supabase: agent_messages

    User->>API: POST /v1/chat {thread_id, message}
    API->>Agent: invoke(message, thread_id)
    Agent->>CP: load thread state (previous messages)
    Agent->>LLM: system prompt + history + message
    opt the question needs model values
        LLM-->>Agent: tool call get_predictions_from_model("2024070212_10_20")
        Agent->>Tool: run tool
        Tool->>Model: POST /v1/predictions
        Model-->>Tool: RH, T, U, V
        Tool-->>Agent: tool result
        Agent->>LLM: history + tool result
    end
    LLM-->>Agent: final answer
    Agent->>CP: save new thread state
    Agent-->>API: answer + tool calls of this turn
    API->>Log: upsert agent_threads, insert agent_messages (one transaction)
    API-->>User: 200 {answer, tool_calls, message_id}
```

## Persistencia (Supabase)

Las tablas se crean al arrancar si no existen: [sql/schema.sql](sql/schema.sql) y `PostgresSaver.setup()`. Todas tienen RLS activado sin policies, así que sólo el backend accede a ellas.

| Tabla | Contenido |
|---|---|
| `agent_threads` | Una fila por `thread_id`, con `created_at` y `updated_at`. |
| `agent_messages` | Una fila por turno: `user_message`, `ai_message`, `tool_calls` (jsonb con nombre, args, resultado y estado), `model` y `latency_ms`. |
| `checkpoints`, `checkpoint_blobs`, `checkpoint_writes`, `checkpoint_migrations` | Memoria del agente (LangGraph `PostgresSaver`): el estado completo de cada hilo, que se restaura en el siguiente mensaje. |

Ejemplo para revisar una conversación desde el SQL Editor de Supabase:

```sql
select created_at, user_message, ai_message, tool_calls
from public.agent_messages where thread_id = 'user-42' order by created_at;
```

## Estructura

```
app/
├── main.py           app + lifespan (DB pool, checkpointer, tables, agent)
├── api.py            endpoints
├── schemas.py        request/response bodies
├── settings.py       configuration from environment variables
├── repository.py     conversation log in Supabase
├── sql/schema.sql
├── agent/
│   ├── core.py       create_agent / run_agent (deepagents)
│   └── prompt.yaml   system prompt
├── tools/
│   ├── tools.py      TOOLS list
│   └── tool_model_pretrained.py
└── requirements.txt
```

## Configuración

Todas las variables se leen del `.env` de la raíz (ver [.env.example](../.env.example)).

| Variable | Default | Uso |
|---|---|---|
| `AGENT_MODEL` | (obligatoria) | LLM en formato `<provider>:<model>`, p. ej. `google_genai:gemini-3.6-flash`. |
| `GOOGLE_API_KEY` | (según el proveedor) | La lee LangChain para Gemini. |
| `MODEL_API_URL` | `http://localhost:8000` | Docker Compose la fija en `http://model-api:8000`. |
| `DATABASE_HOST` / `DATABASE_USER` / `DATABASE_PASSWORD` | (obligatorias) | Las mismas de Supabase que usa `app_modelo`. |

## Ejecutar

Con Docker (levanta también `model-api`, del que depende):

```bash
docker compose -f docker/docker-compose.yaml up --build -d
docker compose -f docker/docker-compose.yaml logs -f agent-api
```

En local, desde la raíz del repo y con `app_modelo` corriendo en el puerto 8000:

```bash
PYTHONPATH=. .venv/bin/python -m uvicorn app.main:app --env-file .env --port 8001
```

Prueba:

```bash
curl -s -X POST localhost:8001/v1/chat -H 'content-type: application/json' \
  -d '{"thread_id": "demo-1", "message": "¿Qué temperatura predice el modelo para 2024070212_10_20?"}'
```
