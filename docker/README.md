# Docker

La orquestacion de los servicios se define en `docker-compose.yaml`.

Desde la raiz del repositorio:

```bash
docker compose -f docker/docker-compose.yaml config
docker compose -f docker/docker-compose.yaml up --build
```

- `model-api`: http://localhost:8000/docs
- `agent-api`: http://localhost:8001/docs
- `frontend`: http://localhost:8080

El modelo monta `backend/app_model/artifacts` desde el host. Deben existir los archivos listados en `backend/app_model/README.md`. Las credenciales se leen desde el archivo `.env` de la raiz; no deben incluirse en commits.
