# Agent API

API REST con un agente conversacional basado en Deep Agents y LangGraph. El agente responde preguntas y consulta la API del modelo cuando necesita valores meteorologicos.

## Endpoints

| Metodo | Ruta | Descripcion |
|---|---|---|
| POST | `/v1/chat` | Envia un mensaje dentro de un hilo persistente |

El endpoint de chat es síncrono porque `run_agent` espera la respuesta completa del proveedor LLM; el frontend consume el JSON final y no muestra respuestas inventadas mientras espera.
| GET | `/health` | Comprueba la base de datos y la API del modelo |

Documentacion: http://localhost:8001/docs

## Configuracion

Variables leidas desde el `.env` de la raiz:

- `AGENT_MODEL`: modelo LLM en formato proveedor:modelo.
- `GOOGLE_API_KEY`: clave del proveedor Gemini.
- `MODEL_API_URL`: URL de la API del modelo. Docker Compose configura `http://model-api:8000`.
- `DATABASE_HOST`, `DATABASE_USER`, `DATABASE_PASSWORD`: conexion al pooler de Supabase.
- `DATABASE_PORT`, `DATABASE_NAME`, `DATABASE_POOL_SIZE`: opciones con valores predeterminados.

## Ejecutar localmente

Desde la raiz del repositorio, con las dependencias instaladas:

```bash
PYTHONPATH=backend uvicorn app_agent.main:app --host 0.0.0.0 --port 8001
```

La API del modelo debe estar disponible en `MODEL_API_URL`.

## Ejecutar con Docker

Desde la raiz:

```bash
docker compose -f docker/docker-compose.yaml up --build agent-api
```

## Persistencia

La memoria de LangGraph y el historial de conversaciones se almacenan en Supabase. El esquema se encuentra en `sql/schema.sql`.
