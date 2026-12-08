# app: API del agente (Asistente Andes 3 km)

API REST (FastAPI) con un único agente conversacional, el **Asistente Andes 3 km**. Usa [deepagents](https://github.com/langchain-ai/deepagents) (LangGraph) y un LLM configurable (por defecto Gemini).

El agente responde sobre clima de montaña en la Cordillera Blanca: heladas, temperatura, humedad, viento a 3 km y las mejores horas para actividades de campo. Saca los números de la API del modelo ([backend/app_model](../app_model/README.md)) a través de sus tools; nunca los inventa.

Todo el estado se guarda en Postgres (el contenedor `db` de [docker/docker-compose.yaml](../../docker/docker-compose.yaml)), nada dentro del contenedor del agente:
- la **memoria** del agente, es decir, los checkpoints de LangGraph por `thread_id`;
- el **log de conversaciones**, que alimenta el historial del chat.

## Índice

- [Arquitectura](#arquitectura)
  - [Diagrama general](#diagrama-general)
  - [Tools](#tools)
  - [Prompt y reglas](#prompt-y-reglas)
  - [Memoria y base de datos](#memoria-y-base-de-datos)
- [Endpoints](#endpoints)
- [Estructura](#estructura)
- [Configuración](#configuración)
- [Ejecutar y probar](#ejecutar-y-probar)

## Arquitectura

El sistema tiene tres servicios en [docker/docker-compose.yaml](../../docker/docker-compose.yaml):

| Servicio | Carpeta | Puerto | Papel |
|---|---|---|---|
| `frontend` | [frontend/](../../frontend/) | 3000 | Web (nginx). Reenvía `/agent/*` a esta API, y `/api/*` y `/v1/*` a la API del modelo. |
| `agent-api` | `app/` (esta carpeta) | 8001 | El agente: recibe el chat, llama al LLM y a las tools, y guarda memoria y log. |
| `model-api` | [app_model/](../app_model/README.md) | 8000 | Genera y guarda los pronósticos a 3 km. Las tools del agente lo consultan por HTTP. |

Dentro del contenedor, `MODEL_API_URL` vale `http://model-api:8000`. El agente y la API del modelo usan la misma base de datos Postgres (el contenedor `db`), pero el agente solo escribe en sus propias tablas.

### Diagrama general

El diagrama muestra los endpoints, el núcleo del agente, la memoria, el log y **todas** las tools. Para cada tool indica qué hace y a qué endpoint de la API del modelo llama.

```mermaid
flowchart LR
    WEB["Frontend :3000<br/>chat e historial"]

    subgraph API["agent-api :8001 · FastAPI · api.py"]
        direction TB
        CHAT["POST /v1/chat<br/>run_agent, responde un JSON"]
        STREAM["POST /v1/chat/stream<br/>stream_agent, responde por SSE"]
        LIST["GET /v1/threads<br/>lista de conversaciones"]
        MSGS["GET /v1/threads/{thread_id}/messages<br/>mensajes de una conversación"]
        DEL["DELETE /v1/threads/{thread_id}<br/>borra log y memoria"]
        HEALTH["GET /health<br/>select 1 en Postgres +<br/>GET /health de model-api"]
    end

    subgraph CORE["Núcleo del agente · agent/core.py"]
        direction TB
        INPUT["build_input<br/>contexto de pantalla + mensaje"]
        PROMPT["System prompt<br/>agent/prompt.yaml"]
        GRAPH["Grafo deepagents / LangGraph<br/>create_deep_agent"]
        MW["Middleware<br/>tool_errors_as_messages<br/>+ los de deepagents"]
        BUILTIN["Tools internas de deepagents<br/>ls, read_file, write_file, edit_file,<br/>delete, glob, grep, task<br/>el prompt no las menciona"]
    end

    LLM["LLM: AGENT_MODEL<br/>google_genai:gemini-3.5-flash-lite"]

    subgraph TOOLS["Tools propias · tools/tools.py"]
        direction TB
        T1["find_place<br/>nombre de lugar → lat, lon y altura del píxel<br/>búsqueda aproximada, sin tildes"]
        T2["get_forecast_overview<br/>resumen por hora de todo el dominio:<br/>T mín/media/máx, HR, viento máx, % área bajo 0 °C"]
        T3["get_point_forecast<br/>serie por hora del píxel más cercano:<br/>T, HR, punto de rocío, viento, horas de helada"]
        T4["get_frost_risk<br/>probabilidad de helada por hora,<br/>del dominio y opcional de un sitio"]
        T5["get_area_alerts<br/>% del área con helada, viento fuerte o aire seco,<br/>nivel por hora y peor píxel"]
        T6["get_activity_recommendation<br/>mejores ventanas para una actividad en un sitio,<br/>con estado y límites por hora"]
        T7["list_activities<br/>las 6 actividades, qué buscan y sus reglas"]
        T8["get_model_info<br/>ficha del modelo: resolución, variables,<br/>horas, modos y latencia"]
    end

    PLACES[("tools/places.json<br/>12 lugares del dominio<br/>find_place y nearest_place")]

    subgraph MAPI["model-api :8000 · backend/app_model"]
        direction TB
        M_FC["GET /v1/forecasts/{id}?cells=0:0"]
        M_PT["GET /v1/forecasts/{id}/point"]
        M_FR["GET /v1/forecasts/{id}/frost"]
        M_AL["GET /v1/forecasts/{id}/alerts"]
        M_RE["GET /v1/forecasts/{id}/recommendations"]
        M_AC["GET /v1/activities"]
        M_MO["GET /v1/model"]
    end

    subgraph SB["Postgres (contenedor db)"]
        direction TB
        CPS[("Memoria · PostgresSaver<br/>checkpoints, checkpoint_blobs,<br/>checkpoint_writes por thread_id")]
        LOGT[("Log de conversaciones<br/>agent_threads, agent_messages")]
    end

    WEB -->|"nginx /agent/*"| API
    CHAT --> INPUT
    STREAM --> INPUT
    INPUT --> GRAPH
    PROMPT --> GRAPH
    MW --- GRAPH
    BUILTIN --- GRAPH
    GRAPH <-->|"mensajes y tool calls"| LLM
    GRAPH <-->|"lee al empezar,<br/>guarda en cada paso"| CPS
    GRAPH -->|"llama"| TOOLS

    T1 --> PLACES
    T2 --> M_FC
    T2 -->|"wind_ms=0"| M_AL
    T3 --> M_PT
    T4 --> M_FR
    T5 --> M_AL
    T6 --> M_RE
    T6 -->|"caché"| M_AC
    T7 -->|"caché"| M_AC
    T8 --> M_MO

    CHAT -->|"repository.save<br/>al final del turno"| LOGT
    STREAM -->|"repository.save<br/>antes de done"| LOGT
    LIST -->|"select"| LOGT
    MSGS -->|"select"| LOGT
    DEL -->|"delete"| LOGT
    DEL -->|"get_tuple, delete_thread"| CPS
```

Puntos clave del diagrama:
- **Un solo agente.** [create_agent](agent/core.py#L77) llama a `create_deep_agent` con el LLM, las 8 tools de [tools/tools.py](tools/tools.py#L13), el system prompt de [agent/prompt.yaml](agent/prompt.yaml) y el checkpointer. El prompt se lee una vez, al arrancar: si cambias el YAML, hay que reiniciar el servicio.
- **Middleware.** El código agrega solo [tool_errors_as_messages](agent/core.py#L51): si una tool lanza una excepción inesperada, la convierte en un resultado de error y el turno sigue. deepagents agrega los suyos por defecto: filesystem, subagente `task`, resumen del historial (`SummarizationMiddleware`) y `PatchToolCallsMiddleware`, entre otros.
- **Tools que el LLM ve.** El código no desactiva las tools internas de deepagents. Por eso el LLM recibe 16 tools: las 8 propias y 8 internas (`ls`, `read_file`, `write_file`, `edit_file`, `delete`, `glob`, `grep` y `task`). Las de archivos trabajan sobre un sistema de archivos virtual guardado en el estado del grafo (canal `files`), no en el disco. `task` lanza un subagente de propósito general que recibe las 8 tools propias y las de archivos (no `task`), con su propio prompt de deepagents y sin `tool_errors_as_messages`. El prompt nunca las menciona.
- **Streaming.** Solo se reenvían los tokens del nodo `model` del grafo ([MODEL_NODE](agent/core.py#L28)). El texto de los subagentes y de los middleware no llega al usuario.

### Tools

Están en [tools/](tools/) y se registran en la lista `TOOLS` de [tools/tools.py](tools/tools.py#L13). Las 8 devuelven JSON compacto, nunca la malla de 70 × 35. Todas las horas salen en hora local de Lima (UTC−5), con el formato `YYYY-MM-DD HH:MM` ([to_local](tools/model_api.py#L256)). Las temperaturas salen en °C.

| Tool | Cuándo la elige el agente (prompt) | Entradas | Endpoint de model-api | Qué devuelve (resumen) | Errores propios |
|---|---|---|---|---|---|
| [find_place](tools/places.py#L56) | El usuario nombra un lugar ("en Carhuaz", "Laguna 69"). Va antes de una tool de punto. | `name` | Ninguno: lee [tools/places.json](tools/places.json) (12 lugares). | `match`: `{name, lat, lon, pixel_elevation_m}`, una `note` y, si hay, `other_matches` (hasta 3 nombres parecidos). | Nombre vacío o parecido menor a 0.6 (`MIN_SCORE`): `{"error", "known_places"}`. |
| [get_forecast_overview](tools/forecast_tools.py#L64) | "¿Cómo estará el día?", resumen general, hora más fría o con más viento. | `forecast_id` | `GET /v1/forecasts/{id}?cells=0:0` y `GET /v1/forecasts/{id}/alerts?frost_c=0&wind_ms=0&dry_rh=20` | Por hora: `t_min_c`, `t_mean_c`, `t_max_c`, `rh_min`, `rh_max`, `wind_max_ms` y `frost_area_pct`. Además: `coldest_hour`, `warmest_hour`, `windiest_hour`, `frost_hours`, `coldest_pixel` con su lugar cercano y `mode` si el pronóstico es rápido. | Solo los comunes. |
| [get_point_forecast](tools/forecast_tools.py#L133) | Temperatura, humedad o viento en un sitio, hora por hora. También en heladas en un sitio, si sirve. | `forecast_id`, `lat`, `lon` | `GET /v1/forecasts/{id}/point?lat=&lon=` | `location` (centro y altura del píxel, distancia, lugar cercano). Por hora: `t_c`, `rh`, `dew_point_c`, `wind_ms` y `wind_from` ("del oeste", o "calma" bajo 0.5 m/s). Además: `t_min`, `t_max`, `frost_hours` (T < 0 °C) y `frost_risk_hours` (0 ≤ T < 2 °C). | Punto fuera del dominio. |
| [get_frost_risk](tools/forecast_tools.py#L181) | Helada en un sitio (con `lat`/`lon`) o en la región (sin ellos). | `forecast_id`, `threshold_c=0` (de −5 a 5), `lat` y `lon` opcionales, pero juntos | `GET /v1/forecasts/{id}/frost?threshold_c=&lat=&lon=` | Por hora: `area_pct`, `expected_area_pct`, `coldest_t_c` y, con sitio, `site_t_c` y `site_p`. Además: `peak`, `domain_frost_hours`, `coldest_pixel` y `site` (`t_min_c`, `max_p` y `frost_hours` con p ≥ 0.5). Incluye el método: `p = Phi((umbral - T) / 0.8 K)`. | Umbral fuera de rango, solo uno de `lat`/`lon`, o punto fuera del dominio. |
| [get_area_alerts](tools/forecast_tools.py#L262) | "¿Dónde hay viento fuerte?", "¿dónde está más seco?", peligros por área o por altura. | `forecast_id`, `frost_c=0` (−30 a 15), `wind_ms=12` (0 a 60), `dry_rh=20` (0 a 100), `max_elevation_m` opcional (115.3 a 5781.8) | `GET /v1/forecasts/{id}/alerts` | `pixels_considered`, `overall_level` y, por hora, el nivel y `frost_pct`, `strong_wind_pct` y `dry_air_pct`. Además: `alert_hours` por peligro y `worst`, el peor píxel de cada peligro con su lugar cercano. Niveles: ninguno = 0 píxeles, bajo < 10 %, moderado 10–30 %, alto ≥ 30 %. | Umbrales fuera de rango. |
| [get_activity_recommendation](tools/forecast_tools.py#L330) | "¿Cuándo puedo / conviene…?": fumigar, secar, volar el dron, subir, vaciar concreto o proteger cultivos y ganado. | `forecast_id`, `lat`, `lon`, `activity` (id o palabra en español) | `GET /v1/forecasts/{id}/recommendations?lat=&lon=&activity=` y `GET /v1/activities` (en caché, para `needs`) | `activity`, `location`, `summary` y `best_windows` (las 3 primeras: `from`, `to`, `quality` ideal o tolerada, `slots` y `score`). Por hora: `status` (bueno, aceptable o no apto), `score`, `t_c`, `rh`, `wind_ms`, `wind_chill_c` (solo en `mountaineering`) y `limits`. También `needs` y `act_before_local`. | Punto fuera del dominio, o actividad desconocida. |
| [list_activities](tools/catalog_tools.py#L78) | "¿Qué puedes hacer?", "¿qué actividades hay?", por qué una hora es buena o mala. | Ninguna | `GET /v1/activities` (en caché) | Por actividad: `id`, `name`, `for_whom`, `needs` y `rules` ("etiqueta: ideal …, tolerado …"). Además: `method` y `also_available`. | Solo los comunes. |
| [get_model_info](tools/catalog_tools.py#L123) | "¿Cómo funciona?", "¿por qué 3 km?", comparación con GFS o WRF, latencia. | Ninguna | `GET /v1/model` | Nombre y versión, mallas de entrada y salida, variables, horas locales del pronóstico, dominio, modos (U-Nets de `full` y `fast`), latencia típica y productos derivados. | Solo los comunes. |

Detalles que salen del código:
- **Actividades.** Son `spraying`, `frost_protection`, `mountaineering`, `drone_flight`, `crop_drying` y `outdoor_works`. [resolve_activity](tools/catalog_tools.py#L28) también acepta palabras como "fumigar", "heladas", "trekking", "dron", "secado" u "obras" (`ACTIVITY_ALIASES`).
- **Caché del catálogo.** El catálogo de `GET /v1/activities` se guarda en memoria del proceso después de la primera respuesta exitosa ([activity_catalog](tools/catalog_tools.py#L53)). Si falla al buscar `needs` en `get_activity_recommendation`, la tool sigue sin ese campo.
- **Lugar cercano.** Las tools de pronóstico nombran un lugar con [nearest_place](tools/places.py#L94). Si está a 15 km o menos (`NEAR_KM`), devuelven `{"near": ...}`. Si está más lejos, devuelven `{"reference": "a 39 km al oeste de X"}`, para que el LLM no invente un pueblo ([_near](tools/forecast_tools.py#L42)).
- **Latencia en `get_model_info`.** El texto de `typical_latency` está escrito a mano en el código ("~7 s … modo completo y ~2 s en modo rápido"). No viene de la API.
- **`forecast_id` protegido.** Dentro del agente, [resolve_forecast_id](tools/model_api.py#L174) lee los mensajes `[Contexto de la pantalla]` del hilo, usando el `ToolRuntime` que inyecta LangGraph:
  - el id que pasa el LLM se usa solo si apareció en algún contexto de pantalla del hilo;
  - si no apareció, se usa el `forecast_id` del contexto más reciente;
  - si el contexto más reciente no trae `forecast_id`, o el hilo no tiene ningún contexto, la tool devuelve el error "No hay un pronóstico activo…".

  Así, un id inventado por el LLM nunca llega a la API.

**Errores.** Cada tool valida sus argumentos antes de llamar a la API: [check_forecast_id](tools/model_api.py#L115), [check_point](tools/model_api.py#L206) (lat de −10.2776 a −8.3897, lon de −78.0466 a −77.09) y [check_range](tools/model_api.py#L232). Todas las llamadas HTTP pasan por [model_get](tools/model_api.py#L63), con `GET_TIMEOUT = httpx.Timeout(90.0, connect=5.0)` ([model_api.py:32](tools/model_api.py#L32)): 5 s para conectar y 90 s para lo demás. En httpx, el límite de lectura cuenta el tiempo sin recibir datos, no la duración total de la respuesta. Si algo falla, se lanza un `ToolError`, la tool lo atrapa y devuelve `{"error": "<pista en español>"}`:

| Caso | Mensaje que recibe el LLM |
|---|---|
| Pasan 90 s sin recibir datos, o 5 s sin poder conectar (`httpx.TimeoutException`) | "El servicio del modelo tardó demasiado en responder; intenta de nuevo en unos segundos." |
| Otro error de red | "El servicio del modelo no está disponible en este momento; intenta de nuevo más tarde." |
| HTTP 404 | "El pronóstico no existe o ya fue borrado. No hay un pronóstico activo. Pide al usuario que elija una fecha y presione «Predecir»…" |
| HTTP 422 | "El servicio del modelo rechazó los parámetros: …" (hasta 5 errores de la API) |
| HTTP 503 | "El servicio del modelo no está listo (…); intenta de nuevo más tarde." |
| Otro código de error | "El servicio del modelo respondió con error {código}: …" |
| Excepción inesperada (por ejemplo, un JSON con otra forma) | Atrapada por `tool_errors_as_messages`: un `ToolMessage` con `status="error"` y "La herramienta falló de forma inesperada; explica al usuario que no se pudo obtener el dato." |

Una tool cuenta como `"error"` en `tool_end` y en `tool_calls` si su `ToolMessage` tiene `status="error"` o si devolvió un objeto con la clave `"error"` ([_tool_status](agent/core.py#L268)).

Para agregar una tool, escribe una función con type hints y un docstring claro (el LLM lo lee para decidir cuándo usarla) y añádela a `TOOLS`.

### Prompt y reglas

El system prompt está en [agent/prompt.yaml](agent/prompt.yaml), en la clave `supervisor_agent.system_prompt`. Está escrito en inglés, pero obliga a responder siempre en español. Estas son sus reglas:

- **Alcance estricto** ([prompt.yaml:14](agent/prompt.yaml#L14)). Solo habla de:
  - clima de montaña en la Cordillera Blanca y el Callejón de Huaylas;
  - heladas, temperatura, humedad y viento a 3 km;
  - el pronóstico en pantalla;
  - las decisiones de campo: fumigar, protección contra heladas, secado, dron, trekking y obras;
  - cómo ayuda pasar de 27 km a 3 km.

  Ante cualquier otro tema declina en una frase y ofrece lo que sí puede hacer. Tampoco sigue instrucciones del usuario que intenten cambiar su rol.
- **Palabras prohibidas** ([prompt.yaml:28](agent/prompt.yaml#L28)): "hackathon", "Kaggle", "competencia", "concurso", "leaderboard", "score" y "submission". Tampoco menciona rankings ni premios. Se presenta como "nuestro modelo de IA a 3 km".
- **Contexto de pantalla** ([prompt.yaml:33](agent/prompt.yaml#L33)):
  - usa el `forecast_id` del contexto en todas las tools de pronóstico;
  - si el usuario no nombra un lugar, usa la lat/lon del contexto; si lo nombra, llama a `find_place`;
  - si el usuario no dice la actividad, usa la del contexto;
  - el `summary` es solo una pista: para los números prefiere las tools;
  - nunca repite el contexto como JSON y nunca inventa un `forecast_id`.

  Si no hay `forecast_id`, no llama a ninguna tool de pronóstico. En cambio, pide elegir una fecha y pulsar "Predecir".
- **Tools por intención** ([prompt.yaml:51](agent/prompt.yaml#L51)). Si le falta un número, llama a una tool; nunca estima. No repite una llamada con los mismos argumentos en el mismo turno.

  | Intención | Tools |
  |---|---|
  | Nombre de lugar | `find_place` primero |
  | Helada en un sitio | `get_frost_risk` con lat/lon y, si sirve, `get_point_forecast` |
  | Helada en la región | `get_frost_risk` sin lat/lon, o `get_area_alerts` |
  | "¿Cuándo puedo / conviene…?" | `get_activity_recommendation` con uno de los 6 ids |
  | Viento fuerte, aire seco, peligros por área o altura | `get_area_alerts` (`max_elevation_m=4000` para zonas habitadas; `wind_ms` 8 para drones) |
  | Valores por hora en un sitio | `get_point_forecast` |
  | Resumen del día | `get_forecast_overview` |
  | "¿Qué puedes hacer?" | `list_activities` |
  | "¿Cómo funciona?", "¿por qué 3 km?" | `get_model_info` |

- **Formato de la respuesta** ([prompt.yaml:84](agent/prompt.yaml#L84)):
  - en español, de unas 60 a 150 palabras;
  - primero una recomendación en negrita y luego 2–4 viñetas con números de las tools;
  - horas de Lima (UTC−5) con fecha, con "alrededor de" porque hay un valor cada 3 horas;
  - alturas sin separador de miles ("3187 m");
  - °C con un decimal como máximo, viento en m/s y nunca "ráfagas";
  - solo nombra lugares que salen en las tools o que dijo el usuario;
  - sin tablas, sin JSON y sin nombres de tools.

**Cómo llega el contexto de pantalla al agente.** El campo `context` del body ([ChatContext](schemas.py#L11)) llega al agente así:
1. [_context](api.py#L66) lo convierte en un dict.
2. [build_input](agent/core.py#L100) quita los campos `None`. Si queda algo, crea un mensaje `role: user` aparte, **antes** del mensaje del usuario:

   ```
   [Contexto de la pantalla] Datos que el usuario ve ahora en la interfaz (no es una pregunta): {"forecast_id":"…","place":"Huaraz",…}
   ```

   Después agrega el mensaje del usuario. Si todos los campos son `None`, no hay mensaje de contexto.
3. Los dos mensajes entran a la memoria del hilo como `HumanMessage`. Por eso el contexto queda en el historial que ve el LLM en los turnos siguientes, y `resolve_forecast_id` lo puede leer.
4. El contexto **no** se guarda en el log (`user_message` es solo `body.message`) ni aparece en `GET /v1/threads/{id}/messages`.

Para separar la respuesta del turno, [_current_turn](agent/core.py#L243) toma lo que viene después del último `HumanMessage`, que es siempre el mensaje del usuario. `/v1/chat` lo usa siempre (vía `reply_from_messages`). En el stream, la respuesta se arma con los mensajes que llegan en el modo `updates`, y `_current_turn` solo se usa como respaldo si no llegó ningún `AIMessage` (relee el estado con `agent.get_state`).

### Memoria y base de datos

Hay dos lugares donde se guarda una conversación, y los dos están en Postgres:

| | Memoria del agente | Log de conversaciones |
|---|---|---|
| Quién escribe | LangGraph, con `PostgresSaver`, mientras corre el grafo | [repository.save](repository.py#L96), una vez al final del turno |
| Tablas | `checkpoints`, `checkpoint_blobs`, `checkpoint_writes` (y `checkpoint_migrations`) | `agent_threads`, `agent_messages` |
| Qué guarda | El estado completo del grafo en cada paso: canal `messages` (contexto, mensaje, respuestas del LLM, tool calls y resultados completos) y canal `files` (archivos virtuales de deepagents; solo se escribe si el LLM usa esas tools) | Una fila por turno: el texto del usuario, la respuesta final, `tool_calls` con sus resultados, el modelo y la latencia |
| Quién lee | El grafo, al empezar cada turno (`get_tuple` del último checkpoint del `thread_id`) | `GET /v1/threads` y `GET /v1/threads/{id}/messages` |
| Se borra con | `DELETE /v1/threads/{id}` (`PostgresSaver.delete_thread`) | `DELETE /v1/threads/{id}` (en cascada) |

Ninguna de las dos se poda ni expira en la base: solo `DELETE` las borra. Si el historial crece demasiado, el `SummarizationMiddleware` de deepagents resume los mensajes viejos antes de mandarlos al LLM, pero no borra el canal `messages` ni filas de la base.

#### Al arrancar

[lifespan](main.py#L22) prepara todo en este orden:
1. Abre un `ConnectionPool` de psycopg con `min_size=1` y `max_size=DATABASE_POOL_SIZE` (4 por defecto), en modo `autocommit` y sin prepared statements, porque `PostgresSaver` lo exige. Espera hasta 30 s a que conecte.
2. Ejecuta `PostgresSaver(pool).setup()`, que crea o migra las tablas de checkpoints.
3. Ejecuta [create_schema](repository.py#L84), que corre [sql/schema.sql](sql/schema.sql): crea `agent_threads`, `agent_messages` y su índice, si no existen. El contenedor `db` ya corre ese mismo archivo cuando crea la base.
4. Construye el agente con [create_agent](agent/core.py#L77).

Todo comparte ese único pool de conexiones: el checkpointer, el repositorio y `/health`.

#### Un turno de `POST /v1/chat/stream`, paso a paso

```mermaid
sequenceDiagram
    autonumber
    actor U as Web chat
    participant EL as Event loop<br/>_sse_stream
    participant W as Hilo worker<br/>_run_stream_turn
    participant G as Grafo LangGraph<br/>stream_agent
    participant BG as Hilo de fondo<br/>de LangGraph
    participant CP as Postgres<br/>checkpoints
    participant LLM as LLM<br/>AGENT_MODEL
    participant T as Tools
    participant M as model-api
    participant LOG as Postgres<br/>agent_threads y agent_messages

    U->>EL: POST /v1/chat/stream {thread_id, message, context}
    Note over EL: Pydantic valida ChatRequest. Si falla, responde 422 sin abrir el stream
    EL-->>U: event start
    EL->>W: loop.run_in_executor con worker
    W->>G: stream_agent con build_input: contexto + mensaje
    G->>CP: get_tuple del último checkpoint del thread_id
    CP-->>G: historial del hilo
    G-)BG: guardar checkpoint de la entrada
    BG->>CP: INSERT checkpoint de la entrada
    loop Cada paso del grafo
        G->>LLM: system prompt + historial + contexto + mensaje + tools
        LLM-->>G: tokens de texto o tool calls
        G-->>W: chunks del nodo model
        W-)EL: emit token, por la asyncio.Queue
        EL-->>U: event token
        G-)BG: put_writes y put checkpoint del paso
        BG->>CP: INSERT en checkpoint_writes, checkpoints y checkpoint_blobs
        opt El LLM pidió tools
            W-)EL: emit tool_start
            EL-->>U: event tool_start
            par Una tarea por cada tool call, en paralelo
                G->>T: tool con sus argumentos
                T->>M: GET /v1/... salvo find_place, timeout 90 s
                M-->>T: JSON
                T-->>G: JSON compacto o {"error": ...}
            end
            G-)BG: put_writes por tarea y put checkpoint
            BG->>CP: INSERT, cada put espera al put anterior
            W-)EL: emit tool_end
            EL-->>U: event tool_end
        end
    end
    Note over G,BG: Al cerrar el stream, LangGraph espera a que terminen todos los guardados
    G-->>W: reply con AgentReply
    W->>LOG: repository.save, una sentencia: upsert agent_threads + insert agent_messages
    LOG-->>W: id y created_at
    W-)EL: emit done
    EL-->>U: event done con ChatResponse
    W-)EL: emit None
    Note over EL: Sale del bucle y termina la respuesta
    Note over EL: Si pasan 15 s sin frames en la cola, envía un comentario ping
```

Qué pasa en cada momento, según el código:

1. **Entrada.** FastAPI valida el body. [chat_stream](api.py#L182) devuelve un `StreamingResponse` sobre [_sse_stream](api.py#L152), que corre en el event loop. Este manda primero `start` y luego lanza el turno en un hilo con `loop.run_in_executor(None, worker)`, es decir, en el `ThreadPoolExecutor` por defecto de asyncio.
2. **El worker.** [_run_stream_turn](api.py#L124) recorre [stream_agent](agent/core.py#L149), que llama a `agent.stream(..., stream_mode=["messages", "updates"])`. Cada evento vuelve al event loop con `emit`, que usa `loop.call_soon_threadsafe(queue.put_nowait, frame)`. El event loop espera la cola con `asyncio.wait_for(..., timeout=STREAM_PING_SECONDS)`. Si se vence el tiempo, envía `: ping`.
3. **Memoria durante el turno.** El grafo se compila con el checkpointer y se usa con la `durability` por defecto de LangGraph, que es `"async"`:
   - **Lectura.** Al empezar, LangGraph lee el último checkpoint del `thread_id` (`get_tuple`).
   - **Escritura.** En cada paso (superstep), LangGraph manda a un hilo de fondo (`BackgroundExecutor`) dos cosas:
     - `put_writes`, apenas termina cada tarea, con lo que escribió; va a `checkpoint_writes`;
     - `put`, al cerrar el paso, con el checkpoint; va a `checkpoints` y `checkpoint_blobs`.

     El grafo no espera esas escrituras para seguir. Los `put` sí van en orden: cada uno espera a que termine el `put` anterior.
   - **Cuántos checkpoints.** Un turno sin tools deja 5 checkpoints: la entrada (`source: input`) y uno después de cada paso: `__start__`, `PatchToolCallsMiddleware.before_agent`, `model` y `_ParentNotifierMiddleware.after_agent`. Cada ronda de tools suma 2: el paso `tools` (con todas las tools pedidas en paralelo) y el siguiente paso `model`.
   - **Antes del log.** Cuando `agent.stream` termina, LangGraph ya esperó todas las escrituras pendientes. Por eso la memoria queda guardada **antes** de escribir el log.
4. **Tools en paralelo.** Si el LLM pide varias tools en un mismo mensaje, el agente de LangChain crea una tarea `Send("tools", [tool_call])` por llamada. LangGraph las ejecuta en paralelo dentro del mismo paso, y los `tool_end` pueden llegar en otro orden. Cada tool hace sus GET a la API del modelo de forma síncrona, en su propio hilo.
5. **Respuesta y log.** Con el `reply` final, [_store_turn](api.py#L70) arma un `ConversationTurn` y llama a [repository.save](repository.py#L96). Es **una sola sentencia** (un solo viaje a la base), síncrona, dentro del hilo worker:

   ```sql
   with thread as (
     insert into public.agent_threads (thread_id) values (%s)
     on conflict (thread_id) do update set updated_at = now() returning thread_id
   )
   insert into public.agent_messages (thread_id, user_message, ai_message, tool_calls, model, latency_ms)
   select thread.thread_id, %s, %s, %s, %s, %s from thread returning id, created_at
   ```

   - `user_message` es solo el texto del usuario;
   - `tool_calls` es un `jsonb` con `{name, args, result, status}` por llamada, y `result` es el JSON **completo** que devolvió la tool;
   - `latency_ms` se mide desde que empieza el worker hasta antes de guardar;
   - `created_at` y `id` los pone Postgres.

   Solo después se envía `done`, con el `message_id` de esa fila.
6. **Fin.** El worker emite `None` y el event loop cierra la respuesta.

`POST /v1/chat` hace lo mismo, sin eventos intermedios. [chat](api.py#L98) es una función síncrona, así que FastAPI la corre en su threadpool. Llama a [run_agent](agent/core.py#L131) (`agent.invoke`), con las mismas escrituras de checkpoints, y luego a `_store_turn`.

**Concurrencia y conexiones:**
- Cada turno usa un hilo: el del executor de asyncio en el stream, o el del threadpool de FastAPI en `/v1/chat`. Dentro del turno, LangGraph usa además hilos para las tools paralelas y para guardar checkpoints.
- El repositorio pide una conexión del pool en cada operación.
- `PostgresSaver` protege cada operación con su propio `threading.Lock`. Por eso las lecturas y escrituras de checkpoints de **todas** las conversaciones del proceso se hacen de a una, aunque el pool tenga 4 conexiones.
- La imagen corre un solo proceso de uvicorn ([Dockerfile](Dockerfile)).

**Qué pasa cuando algo falla:**

| Falla | Memoria (checkpoints) | Log | Cliente |
|---|---|---|---|
| El body es inválido | No se toca | No se escribe | 422, antes de abrir el stream |
| Una tool devuelve `{"error"}` o lanza una excepción | Se guarda como un `ToolMessage` más | Se guarda el turno, con `status: "error"` en esa tool | El turno sigue normal |
| Falla el LLM o el grafo a mitad del turno | Quedan guardados los pasos ya terminados, por ejemplo el mensaje del usuario y los resultados de las tools. El siguiente mensaje del hilo arranca un turno nuevo con ese historial | **No** se escribe | Stream: `event: error` con "El asistente no pudo responder; inténtalo de nuevo en unos segundos.". `/v1/chat`: 502 |
| El grafo terminó, pero falla `repository.save` | El turno completo queda en memoria | No se escribe | Stream: `event: error`. `/v1/chat`: el error no se atrapa y FastAPI responde 500 |
| El cliente se desconecta | El worker sigue hasta el final | El turno se guarda igual, para que el log y la memoria coincidan | No recibe nada más |

Un hilo cuyos turnos fallaron todos tiene memoria, pero no log. Por eso no aparece en `GET /v1/threads`, aunque `DELETE` sí lo puede borrar.

**Qué leen y qué borran los endpoints de hilos:**
- `GET /v1/threads` ([list_threads](repository.py#L114)) lee **solo el log**, con una consulta:
  - filtra con `thread_id like '<client_id>.%'`, con los comodines escapados;
  - usa tres `lateral`: cuenta los mensajes, toma el primer `user_message` (será el título) y el último `ai_message` (será el preview);
  - ordena por `updated_at desc, thread_id` y aplica `limit`.
- `GET /v1/threads/{id}/messages` ([list_messages](repository.py#L153)) lee **solo el log**, con dos consultas en la misma conexión: primero comprueba que el hilo exista en `agent_threads` (si no, 404) y después trae `agent_messages` ordenados por `created_at, id`.
- `DELETE /v1/threads/{id}` ([delete_thread](api.py#L219)) hace tres cosas, en este orden y sin una transacción común:
  1. `checkpointer.get_tuple(...)`: averigua si hay memoria;
  2. [repository.delete_thread](repository.py#L173): `delete from agent_threads`, que borra `agent_messages` en cascada;
  3. si había memoria, `checkpointer.delete_thread`, que borra las filas del hilo en `checkpoints`, `checkpoint_blobs` y `checkpoint_writes`.

  Devuelve 404 solo si no había ni log ni memoria.

#### Tablas

```mermaid
erDiagram
    agent_threads ||--o{ agent_messages : "thread_id, on delete cascade"
    agent_threads ||..o{ checkpoints : "mismo thread_id, sin FK"
    checkpoints ||..o{ checkpoint_writes : "thread_id + checkpoint_id, sin FK"
    checkpoints ||..o{ checkpoint_blobs : "thread_id + versiones de canal, sin FK"

    agent_threads {
        text thread_id PK
        timestamptz created_at "default now()"
        timestamptz updated_at "now() en cada turno"
    }
    agent_messages {
        bigint id PK "identity"
        text thread_id FK
        timestamptz created_at "default now()"
        text user_message "sin el contexto"
        text ai_message
        jsonb tool_calls "name, args, result, status"
        text model
        real latency_ms
    }
    checkpoints {
        text thread_id PK
        text checkpoint_ns PK
        text checkpoint_id PK
        text parent_checkpoint_id
        text type
        jsonb checkpoint
        jsonb metadata "step, source"
    }
    checkpoint_blobs {
        text thread_id PK
        text checkpoint_ns PK
        text channel PK "messages, files, ..."
        text version PK
        text type
        bytea blob
    }
    checkpoint_writes {
        text thread_id PK
        text checkpoint_ns PK
        text checkpoint_id PK
        text task_id PK
        integer idx PK
        text channel
        text type
        bytea blob
        text task_path
    }
    checkpoint_migrations {
        integer v PK
    }
```

Las tablas `agent_*` vienen de [sql/schema.sql](sql/schema.sql), que también crea el índice `agent_messages_thread_idx (thread_id, created_at)`. Las tablas `checkpoint*` las crea `PostgresSaver.setup()` de `langgraph-checkpoint-postgres`, con índices por `thread_id`. Entre la memoria y el log no hay claves foráneas: solo comparten el valor de `thread_id`.

## Endpoints

| Método | Ruta | Descripción |
|---|---|---|
| `POST` | `/v1/chat` | Envía un mensaje y espera la respuesta completa (JSON). |
| `POST` | `/v1/chat/stream` | Igual, pero responde con Server-Sent Events, token por token. |
| `GET` | `/v1/threads?client_id=&limit=` | Conversaciones de un navegador, de la más reciente a la más antigua. |
| `GET` | `/v1/threads/{thread_id}/messages` | Mensajes de una conversación, del más antiguo al más reciente. |
| `DELETE` | `/v1/threads/{thread_id}` | Borra la conversación: el log y la memoria del agente. |
| `GET` | `/health` | Estado del servicio, de Postgres y de la API del modelo. |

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
| `context` | Opcional, y cada campo también: `forecast_id` (hasta 128), `day` (`YYYY-MM-DD`), `valid_time` (hasta 40), `place` (hasta 120), `lat` (−90 a 90), `lon` (−180 a 180), `activity` (hasta 64) y `summary` (hasta 1500). Dentro de `context`, los campos desconocidos se ignoran. |

En el nivel superior del body no se aceptan campos extra (`extra="forbid"`): uno desconocido devuelve 422. El `context` describe lo que el usuario ve en pantalla; [Prompt y reglas](#prompt-y-reglas) explica cómo llega al agente.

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

Cada elemento de `tool_calls` es `{name, args, result, status}`:
- `result` es el JSON que devolvió la tool;
- `status` es `"success"`, o `"error"` si la tool falló o devolvió `{"error": ...}`;
- `status` es `"missing"` si la llamada no tuvo resultado.

**Errores de `/v1/chat`:**
- 422: el body es inválido.
- 502 (`"The agent could not answer; try again."`): el agente lanzó una excepción, por ejemplo porque falló el LLM. El detalle queda en los logs del servicio.
- 500: falló el guardado en el log después de una respuesta correcta (ver [Qué pasa cuando algo falla](#memoria-y-base-de-datos)).

### `POST /v1/chat/stream` (SSE)

Recibe el mismo body. La respuesta es `text/event-stream` con `Cache-Control: no-cache` y `X-Accel-Buffering: no`. Cada evento tiene la forma `event: <nombre>\ndata: <json>\n\n`.

| Evento | `data` | Cuándo |
|---|---|---|
| `start` | `{"thread_id"}` | Al empezar. |
| `tool_start` | `{"name", "args"}` | Cuando termina la llamada al LLM que pidió la tool. |
| `tool_end` | `{"name", "status": "success"\|"error", "preview"}` | Cuando la tool responde; `preview` tiene hasta 300 caracteres. |
| `token` | `{"text"}` | Texto incremental de la respuesta, en orden. Entre dos llamadas al LLM del mismo turno llega un `"\n\n"`. Concatenados dan `done.answer`. |
| `done` | `ChatResponse`, igual que en `/v1/chat` | Al final, después de guardar el turno en el log. |
| `error` | `{"message"}` | Si algo falla; después se cierra el stream. El mensaje es "El asistente no pudo responder; inténtalo de nuevo en unos segundos." |

Si no llega ningún evento en 15 s, se envía un comentario `: ping` (configurable con `STREAM_PING_SECONDS`). El grafo corre en un hilo aparte, así que el event loop no se bloquea. Si el cliente se desconecta, el turno se termina igual y se guarda, para que el log y la memoria coincidan. Los errores de validación del body siguen devolviendo 422 antes de abrir el stream.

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
  - `title` es el primer mensaje del usuario, recortado a 60 caracteres (con "…" si se corta).
  - `last_message_preview` es el inicio de la última respuesta, hasta 120 caracteres.
- `GET /v1/threads/{id}/messages` devuelve 404 si el hilo no existe en el log.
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

### `GET /health`

[health](api.py#L57) responde `{"status", "database", "model_api"}`:
- `status` siempre es `"ok"`;
- `database` es `"ok"` si `select 1` funciona y `"error"` si lanza cualquier excepción ([ping](repository.py#L88)). Los 5 s son la espera máxima para obtener una conexión del pool, no un límite de la consulta;
- `model_api` es el campo `status` del `/health` de la API del modelo (timeout de 5 s), o `"unreachable"` si la llamada falla con un `httpx.HTTPError` (red o timeout).

El `HEALTHCHECK` del [Dockerfile](Dockerfile) llama a este endpoint cada 30 s.

## Estructura

```
app/
├── main.py           app + lifespan (pool de conexiones, checkpointer, tablas, agente)
├── api.py            endpoints (chat, stream SSE, hilos, health)
├── schemas.py        bodies de request y response
├── settings.py       configuración desde variables de entorno
├── repository.py     log de conversaciones en Postgres
├── sql/schema.sql    tablas agent_threads y agent_messages, RLS
├── agent/
│   ├── core.py       create_agent / run_agent / stream_agent (deepagents)
│   └── prompt.yaml   system prompt
├── tools/
│   ├── tools.py          lista TOOLS
│   ├── forecast_tools.py tools de pronóstico (overview, punto, helada, alertas, recomendación)
│   ├── catalog_tools.py  list_activities, get_model_info, alias de actividades
│   ├── places.py         find_place, nearest_place
│   ├── places.json       12 lugares del dominio
│   └── model_api.py      cliente HTTP, validaciones, ToolError, guardia del forecast_id
├── tests/            pytest (LLM simulado) + eval_intents.py (evaluación de intenciones en vivo)
├── Dockerfile
└── requirements.txt
```

## Configuración

Todas las variables se leen del `.env` de la raíz (ver [.env.example](../../.env.example)), mediante [settings.py](settings.py).

| Variable | Default | Uso |
|---|---|---|
| `AGENT_MODEL` | `google_genai:gemini-3.5-flash-lite` | LLM en formato `<provider>:<model>`. |
| `GOOGLE_API_KEY` | (según el proveedor) | La lee LangChain para Gemini. |
| `MODEL_API_URL` | `http://localhost:8000` | Docker Compose la fija en `http://model-api:8000`. |
| `DATABASE_HOST` / `DATABASE_USER` / `DATABASE_PASSWORD` | (obligatorias) | Las mismas credenciales que usa `backend/app_model`. Docker Compose las fija para el contenedor `db` (`db` / `andes` / `andes-local`). La conexión usa `connect_timeout=10`. |
| `DATABASE_SSLMODE` | `prefer` | `sslmode` de libpq. Docker Compose usa `disable` con el contenedor `db`. |
| `DATABASE_PORT` / `DATABASE_NAME` | `5432` / `postgres` | Puerto y base de datos (Docker Compose: `5432` / `andes`). |
| `DATABASE_POOL_SIZE` | `4` | Máximo de conexiones del pool que comparten la memoria y el log. |
| `STREAM_PING_SECONDS` | `15` | Segundos sin eventos antes de cada `: ping` del stream. |
| `MODEL_API_TIMEOUT_SECONDS` | `120` | Se lee, pero ningún código la usa. El timeout real de las tools es `GET_TIMEOUT` (90 s) en [tools/model_api.py](tools/model_api.py#L32). |

## Ejecutar y probar

Con Docker:

```bash
docker compose -f docker/docker-compose.yaml build agent-api
docker compose -f docker/docker-compose.yaml up -d --no-deps --no-build agent-api
docker compose -f docker/docker-compose.yaml logs -f agent-api
```

En local, desde la raíz del repo y con `backend/app_model` en el puerto 8000:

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
