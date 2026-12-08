# Backend

El backend contiene dos servicios FastAPI independientes:

- `app_model/`: carga el ensamble JADNet + Ridge y expone la API de inferencia.
- `app_agent/`: expone el agente conversacional y consume la API del modelo.

Cada servicio tiene sus dependencias y Dockerfile. La configuracion compartida de contenedores esta en `docker/docker-compose.yaml`.

## Requisitos

- Docker Engine y Docker Compose.
- Archivo `.env` en la raiz con la clave del proveedor LLM (`GOOGLE_API_KEY`). La base de datos es el contenedor Postgres `db` del compose: no hace falta configurarla.
- Bundle de inferencia completo en `backend/app_model/artifacts/`, conforme a las rutas de `manifest.json` (pesos U-Net, coeficientes `.npz` y `static.npz`). Estos archivos grandes no se versionan en Git; sin ellos `model-api` no puede arrancar.

Los archivos NPZ de la competencia no se versionan en Git. Si faltan, el servicio de modelo no podra iniciar.

## Ejecutar

Desde la raiz:

```bash
docker compose -f docker/docker-compose.yaml config
docker compose -f docker/docker-compose.yaml up --build
```

- Modelo: http://localhost:8000/docs
- Agente: http://localhost:8001/docs

Se levantan 4 contenedores: `db` (Postgres 17), `model-api`, `agent-api` y `frontend` (http://localhost:3000). Los dos servicios del backend esperan a que `db` este `healthy`, y el agente espera ademas el healthcheck del modelo. Ambos guardan sus datos en la misma base (`andes`), cada uno en sus propias tablas.
