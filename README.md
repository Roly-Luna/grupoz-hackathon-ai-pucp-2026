# GrupoZ — Hackathon IA PUCP 2026

Proyecto de downscaling meteorologico para la Cordillera Blanca. El modelo transforma variables GFS de baja resolucion en estimaciones de mayor resolucion para RH, T, U y V.

## Estructura

```text
backend/
  app_agent/            API conversacional
  app_model/            API de inferencia y paquete JADNet
docker/                 Docker Compose y documentacion
frontend/               Aplicacion web React + TypeScript
training/               Experimentos, analisis, pruebas y artefactos
configs/                Configuracion de entrenamiento
jadnet/                 Paquete Python usado por entrenamiento
modal_app/              Entrenamiento e inferencia en Modal
scripts/                Utilidades del proyecto
docs/                   Documentacion tecnica
```

## Entorno de entrenamiento

Se utiliza `uv` con `pyproject.toml` y `uv.lock` en la raiz:

```bash
uv sync
uv run pytest training/tests
```

Los datos de Kaggle y los NPZ de inferencia se descargan o preparan localmente y no se suben al repositorio.

## Backend

Los servicios se ejecutan con Docker Compose. Consulta [Backend](backend/README.md) y [Docker](docker/README.md) para los requisitos, variables de entorno y artefactos necesarios.

## Frontend

La interfaz web se sirve con Nginx en http://localhost:8080. Consulta [Frontend](frontend/README.md) para desarrollo, componentes y configuracion.

## Workflow
  ```mermaid
  flowchart LR
      User -->|POST /v1/chat| Agent[agent-api :8001]
      Agent -->|tool: POST /v1/predictions| Model[model-api :8000]
      Agent -->|memory + conversations| DB[(Supabase Postgres)]
      Model -->|predictions| DB
      Agent -->|prompt| LLM[LLM provider]
  ```