# Backend

El backend contiene dos servicios FastAPI independientes:

- `app_model/`: carga el ensamble JADNet + Ridge y expone la API de inferencia.
- `app_agent/`: expone el agente conversacional y consume la API del modelo.

Cada servicio tiene sus dependencias y Dockerfile. La configuracion compartida de contenedores esta en `docker/docker-compose.yaml`.

## Requisitos

- Docker Engine y Docker Compose.
- Archivo `.env` en la raiz con las variables de Supabase y del proveedor LLM.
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

El agente espera a que el servicio del modelo pase su healthcheck. La API del modelo tambien necesita conectarse a Supabase durante el arranque.
