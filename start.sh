#!/usr/bin/env sh
# Builds and starts the 4 containers (db, model-api, agent-api, frontend) with one docker compose command, waits until
# all of them are healthy and prints the URLs of the web and of the Swagger docs of both APIs.
# Usage, from anywhere:  ./start.sh          (extra arguments go to `docker compose up`, e.g. ./start.sh --no-build)
set -eu
cd "$(dirname "$0")"

COMPOSE="docker compose -f docker/docker-compose.yaml"

if [ ! -f .env ]; then
    echo "Aviso: no existe .env (cópialo con: cp .env.example .env). Sin GOOGLE_API_KEY el chat no responde." >&2
fi

if ! $COMPOSE up --build -d --wait "$@"; then
    echo >&2
    echo "Algún contenedor no quedó healthy. Revisa:  $COMPOSE ps  y  $COMPOSE logs <servicio>" >&2
    exit 1
fi

cat <<'EOF'

  Andes 3 km está listo (db, model-api, agent-api y frontend: healthy)

  Web (frontend) .............. http://localhost:3000
  Swagger API del modelo ...... http://localhost:8000/docs
  Swagger API del asistente ... http://localhost:8001/docs

  Base de datos:  docker compose -f docker/docker-compose.yaml exec db psql -U andes -d andes
  Detener:        docker compose -f docker/docker-compose.yaml down

EOF
