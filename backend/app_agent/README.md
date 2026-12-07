# app: API del agente (Asistente Andes 3 km)

API REST (FastAPI) con un único agente conversacional, el **Asistente Andes 3 km**. Usa [deepagents](https://github.com/langchain-ai/deepagents) (LangGraph) y un LLM configurable (por defecto Gemini).

El agente responde sobre clima de montaña en la Cordillera Blanca: heladas, temperatura, humedad, viento a 3 km y las mejores horas para actividades de campo. Saca los números de la API del modelo ([app_modelo](../app_modelo/README.md)) a través de sus tools; nunca los inventa.

Todo el estado se guarda en Supabase, nada en local:
- la **memoria** del agente, es decir, los checkpoints de LangGraph por `thread_id`;
- el **log de conversaciones**, que alimenta el historial del chat.

## Endpoints

| Método | Ruta | Descripción |
|---|---|---|
| `POST` | `/v1/chat` | Envía un mensaje y espera la respuesta completa (JSON). |
| `POST` | `/v1/chat/stream` | Igual, pero responde con Server-Sent Events, token por token. |
| `GET` | `/v1/threads?client_id=&limit=` | Conversaciones de un navegador, de la más reciente a la más antigua. |
| `GET` | `/v1/threads/{thread_id}/messages` | Mensajes de una conversación, del más antiguo al más reciente. |
| `DELETE` | `/v1/threads/{thread_id}` | Borra la conversación: el log y la memoria del agente. |
| `GET` | `/health` | Estado del servicio, de Supabase y de la API del modelo. |

La documentación interactiva está en `http://localhost:8001/docs`. Desde la web, nginx expone esta API en `/agent/*`.

### Request de chat (`/v1/chat` y `/v1/chat/stream`)

```json
{
  "thread_id": "k3f9a0b1c2d3.m1x2y3",
  "message": "¿Cuándo conviene fumigar en Carhuaz?",
  "context": {
    "forecast_id": "4889969e-fd21-4d4e-b01c-6aa87f4afd6e",
    "day": "2024-07-10", "valid_time": "2024-07-10T06:00:00Z",
    "place": "Huaraz", "lat": -9.527, "lon": -77.528,
    "activity": "frost_protection",
    "summary": "Pronóstico 10/07/2024, Huaraz 3052 m: T mín IA -1.2 °C vs GFS 3.4 °C"
  }
}
```

| Campo | Regla |
|---|---|
| `thread_id` | De 1 a 128 caracteres `[A-Za-z0-9_.:-]`. Si se reutiliza, el agente recuerda la conversación. La web usa `"<client_id>.<aleatorio>"`. |
| `message` | De 1 a 4000 caracteres. Es lo único que se guarda como `user_message`. |
| `context` | Opcional, y cada campo también: `day` en formato `YYYY-MM-DD`, `lat` y `lon` válidas, `summary` de hasta 1500 caracteres. Los campos desconocidos se ignoran. |

El `context` describe lo que el usuario ve en pantalla. Llega al agente como un mensaje aparte, `[Contexto de la pantalla] {json}`, justo antes del mensaje del usuario. Queda en la memoria del hilo, pero no se guarda en el log ni aparece en el historial.

Response de `/v1/chat` (200), capturada en vivo con otro hilo y recortada:

```json
{
  "message_id": 46,
  "thread_id": "livetest0001.s2",
  "created_at": "2026-12-06T00:17:48.702877Z",
  "model": "google_genai:gemini-3.5-flash-lite",
  "answer": "Solo puedo ayudarte con el clima de montaña de la Cordillera Blanca: heladas, viento, humedad y las mejores horas para tus actividades. ¿Quieres que revise el pronóstico?",
  "tool_calls": [],
  "latency_ms": 4983.4
}
```

Cada elemento de `tool_calls` es `{name, args, result, status}`. `status` es `"error"` si la tool falló o devolvió `{"error": ...}`.

**Errores de `/v1/chat`:**
- 422: el body es inválido.
- 502: falló el LLM. El detalle queda en los logs del servicio.

### `POST /v1/chat/stream` (SSE)

Recibe el mismo body. La respuesta es `text/event-stream` con `Cache-Control: no-cache` y `X-Accel-Buffering: no`. Cada evento tiene la forma `event: <nombre>\ndata: <json>\n\n`.

| Evento | `data` | Cuándo |
|---|---|---|
| `start` | `{"thread_id"}` | Al empezar. |
| `tool_start` | `{"name", "args"}` | Cuando el LLM decide llamar a una tool. |
| `tool_end` | `{"name", "status": "success"\|"error", "preview"}` | Cuando la tool responde; `preview` tiene hasta 300 caracteres. |
| `token` | `{"text"}` | Texto incremental de la respuesta, en orden. Concatenados dan exactamente `done.answer`. |
| `done` | `ChatResponse`, igual que en `/v1/chat` | Al final, después de guardar el turno en el log. |
| `error` | `{"message"}` | Si algo falla; después se cierra el stream. Por ejemplo: "El asistente no pudo responder; inténtalo de nuevo en unos segundos." |

Si el agente tarda, cada 15 s llega un comentario `: ping` (configurable con `STREAM_PING_SECONDS`). El grafo corre en un hilo aparte, así que el event loop no se bloquea. Si el cliente se desconecta, el turno se termina igual y se guarda, para que el log y la memoria coincidan. Los errores de validación del body siguen devolviendo 422 antes de abrir el stream.

Captura en vivo a través de nginx (`curl -N localhost:3000/agent/v1/chat/stream`), con la marca de tiempo de cada línea y recortada:

```
+  0.00s event: start              data: {"thread_id": "livetest0001.s3"}
+  1.74s event: tool_start         data: {"name": "find_place", "args": {"name": "Carhuaz"}}
+  1.74s event: tool_end           data: {"name": "find_place", "status": "success", "preview": "{\"match\": {\"name\": \"Carhuaz\", \"lat\": -9.282, ...
+  3.22s event: tool_start         data: {"name": "get_activity_recommendation", "args": {"lon": -77.646, "forecast_id": "4889...", "activity": "spraying", "lat": -9.282}}
+  4.96s event: tool_end           data: {"name": "get_activity_recommendation", "status": "success", "preview": "{\"activity\": {\"id\": \"spraying\", ...
+  5.67s event: token              data: {"text": "**La"}
+  5.68s event: token              data: {"text": " mejor ventana para fumigar en Carhuaz es entre las 22:00"}
+  5.81s event: token              data: {"text": " del 09/07 y las 01:00 del 10/07**, cuando"}
   ...  (17 tokens en 0.7 s)
+  6.34s event: token              data: {"text": " detalle."}
+  7.19s event: done               data: {"message_id":53,"thread_id":"livetest0001.s3",...,"answer":"**La mejor ventana ...","tool_calls":[...],"latency_ms":7015.9}
```

Si una tool tarda más de 15 s, aparece `+ 16.95s : ping` entre `tool_start` y `tool_end`.

### Conversaciones (sin login)

- La web guarda en `localStorage` un `client_id` aleatorio `[A-Za-z0-9_-]{8,40}` y crea cada conversación como `"<client_id>.<aleatorio>"`. No hace falta cambiar el esquema.
- `GET /v1/threads` devuelve los hilos cuyo id empieza por `"<client_id>."`, con los comodines de LIKE escapados, ordenados por `updated_at` de forma descendente.
  - `limit` va de 1 a 100; por defecto es 50.
  - Un `client_id` inválido devuelve 422.
  - `title` es el primer mensaje del usuario, recortado a 60 caracteres.
  - `last_message_preview` es el inicio de la última respuesta, hasta 120 caracteres.
- `GET /v1/threads/{id}/messages` devuelve 404 si el hilo no existe.
- `DELETE /v1/threads/{id}` devuelve 204 y borra:
  - las filas de `agent_threads` y `agent_messages`;
  - los checkpoints de LangGraph, con `PostgresSaver.delete_thread`.

  Devuelve 404 si no había ni log ni memoria.

```json
GET /v1/threads?client_id=livetest0001
{"threads": [
  {"thread_id": "livetest0001.s3", "title": "¿Cuándo conviene fumigar en Carhuaz?",
   "created_at": "2026-12-06T00:19:34.445028Z", "updated_at": "2026-12-06T00:19:34.445028Z", "message_count": 1,
   "last_message_preview": "**La mejor ventana para fumigar en Carhuaz es entre las 22:00 del 09/07 y las 01:00 del 10/07**, cuando las condiciones…"},
  {"thread_id": "livetest0001.s1", "title": "¿Habrá helada esta noche en Huaraz? ¿Qué hago con mis culti…",
   "created_at": "2026-12-06T00:17:22.169908Z", "updated_at": "2026-12-06T00:18:17.269358Z", "message_count": 2,
   "last_message_preview": "**El momento más frío en Huaraz se registra al inicio y al final del periodo analizado, con 6.2 °C**. * **Hora más fría…"}
]}

GET /v1/threads/livetest0001.s3/messages
{"thread_id": "livetest0001.s3", "messages": [
  {"id": 53, "created_at": "2026-12-06T00:19:34.445028Z",
   "user_message": "¿Cuándo conviene fumigar en Carhuaz?",
   "ai_message": "**La mejor ventana para fumigar en Carhuaz es entre las 22:00 del 09/07 y las 01:00 del 10/07**, …",
   "tool_calls": [{"name": "find_place", "args": {"name": "Carhuaz"}, "result": {...}, "status": "success"},
                  {"name": "get_activity_recommendation", "args": {"lat": -9.282, "lon": -77.646, "activity": "spraying", "forecast_id": "4889..."}, "result": {...}, "status": "success"}],
   "latency_ms": 7015.9}
]}

DELETE /v1/threads/livetest0001.s3   -> 204 (otra vez -> 404)
```

## Tools

Están en [tools/](tools/) y se registran en [tools/tools.py](tools/tools.py). Llaman a `MODEL_API_URL` y devuelven JSON compacto, nunca la malla de 70 × 35.

| Tool | Para qué |
|---|---|
| `find_place(name)` | Lat, lon y altura de un lugar del dominio, a partir de una lista incluida ([tools/places.json](tools/places.json)). La búsqueda es aproximada y no distingue tildes. |
| `get_forecast_overview(forecast_id)` | Resumen por hora local: T mín/máx/media, HR mín/máx, viento máximo y % del área bajo 0 °C. |
| `get_point_forecast(forecast_id, lat, lon)` | Serie horaria del píxel de 3 km más cercano: T, HR, viento y dirección, más su altura y las horas de helada. |
| `get_frost_risk(forecast_id, threshold_c=0, lat=None, lon=None)` | Probabilidad de helada por hora, para el dominio y/o el punto. |
| `get_area_alerts(forecast_id, frost_c=0, wind_ms=12, dry_rh=20, max_elevation_m=None)` | % del área en alerta por hora y las horas con alertas. |
| `get_activity_recommendation(forecast_id, lat, lon, activity)` | Mejores ventanas, ideales o toleradas, en hora local, con sus motivos. |
| `list_activities()` | Ids de las actividades, con su nombre en español y lo que requieren. |
| `get_model_info()` | Qué hace el modelo: resolución, variables y latencia típica. |

Las actividades son `spraying`, `frost_protection`, `mountaineering`, `drone_flight`, `crop_drying` y `outdoor_works`.

Los argumentos se validan contra los límites de la API: dominio de lat/lon y umbrales. Si algo falla, la tool devuelve `{"error": "<pista en español>"}`. Si una tool lanza una excepción inesperada, el middleware `tool_errors_as_messages` ([agent/core.py](agent/core.py)) la convierte en un resultado de error y el turno sigue. Para agregar una tool, escribe una función con type hints y un docstring claro y añádela a `TOOLS`.

## Alcance y comportamiento del agente

El system prompt está en [agent/prompt.yaml](agent/prompt.yaml).

- **Solo** habla de:
  - clima de montaña en la Cordillera Blanca y el Callejón de Huaylas;
  - heladas, temperatura, humedad y viento a 3 km;
  - el pronóstico en pantalla;
  - las decisiones de campo: fumigar, protección contra heladas, secado, dron, trekking y obras;
  - cómo ayuda pasar de 27 km a 3 km.
- Ante cualquier otro tema declina en una frase y ofrece lo que sí puede hacer.
- Se presenta como "Asistente Andes 3 km" y nunca menciona concursos, rankings ni plataformas de competencia.
- Elige las tools según la intención:

  | Intención | Tools |
  |---|---|
  | Heladas | `get_frost_risk` y `get_point_forecast` |
  | "¿Cuándo conviene…?" | `get_activity_recommendation`, con `find_place` o con la lat/lon del contexto |
  | "¿Dónde hay viento o está seco?" | `get_area_alerts` |
  | Resumen del día | `get_forecast_overview` |
  | "¿Qué puedes hacer?" | `list_activities` |

- Si le falta un número, llama a una tool.
- Usa el `forecast_id`, la lat/lon y la actividad del contexto cuando el usuario no los indica. Si no hay `forecast_id`, pide elegir una fecha y pulsar "Predecir".
- Responde en español: primero una recomendación clara y luego 2–4 viñetas de evidencia, con hora de Lima (UTC−5) y fecha, en °C.

## Flujo de un mensaje (stream)

```mermaid
sequenceDiagram
    autonumber
    actor User as Web (chat)
    participant API as Agent API
    participant Agent as Deep agent (LangGraph, worker thread)
    participant CP as Supabase: checkpoints
    participant LLM as LLM (AGENT_MODEL)
    participant Model as Model API (app_modelo)
    participant Log as Supabase: agent_messages

    User->>API: POST /v1/chat/stream {thread_id, message, context}
    API-->>User: event start
    API->>Agent: stream([contexto], message, thread_id)
    Agent->>CP: load thread state
    Agent->>LLM: system prompt + history + context + message
    opt needs numbers
        LLM-->>Agent: tool call (e.g. get_frost_risk)
        API-->>User: event tool_start
        Agent->>Model: GET /v1/forecasts/{id}/frost
        Model-->>Agent: compact JSON
        API-->>User: event tool_end
    end
    LLM-->>Agent: answer tokens
    API-->>User: event token (xN)
    Agent->>CP: save thread state
    API->>Log: upsert agent_threads + insert agent_messages (one statement)
    API-->>User: event done (ChatResponse)
```

`/v1/chat` sigue el mismo camino con `invoke`, sin eventos intermedios.

## Persistencia (Supabase)

Las tablas se crean al arrancar si no existen: [sql/schema.sql](sql/schema.sql) y `PostgresSaver.setup()`. Todas tienen RLS activado y ninguna policy, así que solo el backend puede leerlas.

| Tabla | Contenido |
|---|---|
| `agent_threads` | Una fila por `thread_id`, con `created_at` y `updated_at`. |
| `agent_messages` | Una fila por turno: `user_message` (sin el contexto), `ai_message`, `tool_calls` (jsonb), `model` y `latency_ms`. |
| `checkpoints`, `checkpoint_blobs`, `checkpoint_writes`, `checkpoint_migrations` | Memoria del agente (`PostgresSaver`), con el estado completo de cada hilo. |

## Estructura

```
app/
├── main.py           app + lifespan (DB pool, checkpointer, tables, agent)
├── api.py            endpoints (chat, SSE stream, threads)
├── schemas.py        request/response bodies
├── settings.py       configuration from environment variables
├── repository.py     conversation log in Supabase
├── sql/schema.sql
├── agent/
│   ├── core.py       create_agent / run_agent / stream_agent (deepagents)
│   └── prompt.yaml   system prompt
├── tools/            tools.py (TOOLS), forecast_tools.py, catalog_tools.py, places.py, model_api.py
├── tests/            pytest (fake LLM) + eval_intents.py (live intent evaluation)
└── requirements.txt
```

## Configuración

Todas las variables se leen del `.env` de la raíz (ver [.env.example](../.env.example)).

| Variable | Default | Uso |
|---|---|---|
| `AGENT_MODEL` | `google_genai:gemini-3.5-flash-lite` | LLM en formato `<provider>:<model>`. |
| `GOOGLE_API_KEY` | (según el proveedor) | La lee LangChain para Gemini. |
| `MODEL_API_URL` | `http://localhost:8000` | Docker Compose la fija en `http://model-api:8000`. |
| `DATABASE_HOST` / `DATABASE_USER` / `DATABASE_PASSWORD` | (obligatorias) | Las mismas credenciales de Supabase que usa `app_modelo`. |
| `STREAM_PING_SECONDS` | `15` | Segundos entre cada `: ping` del stream. |

## Ejecutar y probar

Con Docker:

```bash
docker compose -f docker/docker-compose.yaml build agent-api
docker compose -f docker/docker-compose.yaml up -d --no-deps --no-build agent-api
docker compose -f docker/docker-compose.yaml logs -f agent-api
```

En local, desde la raíz del repo y con `app_modelo` en el puerto 8000:

```bash
PYTHONPATH=. .venv/bin/python -m uvicorn app.main:app --env-file .env --port 8001
```

Tests: `test_api_agent.py` usa el grafo real de deepagents con un LLM simulado, un checkpointer en memoria y un
repositorio falso; `test_tools.py` prueba las herramientas contra la API del modelo en vivo (`:8000`).

```bash
PYTHONPATH=. .venv/bin/python -m pytest app/tests -q
```

Evaluación de intenciones (en vivo, con el LLM real; no es parte de la suite): crea un pronóstico, envía 10 preguntas
por `POST /v1/chat/stream` (helada, fumigar, viento, resumen, actividades, fuera de tema, palabras prohibidas, trekking,
sin pronóstico, downscaling) y revisa las herramientas elegidas, el español, que no aparezcan palabras prohibidas, que
los números de la respuesta salgan de las herramientas y que los tokens lleguen en streaming. Al final borra los hilos y
el pronóstico.

```bash
.venv/bin/python app/tests/eval_intents.py --out /tmp/eval --runs 2
```

Stream de prueba:

```bash
curl -N -X POST localhost:8001/v1/chat/stream -H 'content-type: application/json' \
  -d '{"thread_id": "demo-client01.t1", "message": "¿Habrá helada esta noche en Huaraz?", "context": {"forecast_id": "<id>"}}'
```
