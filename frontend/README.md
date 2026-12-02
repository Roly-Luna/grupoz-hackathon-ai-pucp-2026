# Andes Intelligence — Frontend

Aplicacion web para explorar el modelo de downscaling GFS -> WRF de la Cordillera Blanca.

## Stack

- React 19 + TypeScript + Vite.
- Tailwind CSS v4 y CSS propio con tokens de diseno.
- TanStack Query para consultas, cache y estados de carga.
- Zustand para tema y estado persistente de sesion.
- Recharts para graficos meteorologicos.
- Lucide React para iconografia.
- Nginx para servir el build y enrutar las APIs.

## Funcionalidades

- Dashboard con estado de Model API, Agent API y base de datos.
- Consulta de inferencia por fecha, hora UTC y celda de la grilla WRF.
- Visualizacion de RH, temperatura y componentes del viento.
- Exportacion de resultados a CSV.
- Chat conectado al agente mediante POST /v1/chat.
- Modo claro/oscuro persistente y adaptable al tema del sistema.
- Diseno responsive para escritorio, tablet y movil.

## Desarrollo local

Requiere Node.js 22 o superior.

```bash
cd frontend
npm install
npm run dev
```

Vite configura proxies locales hacia http://localhost:8000 (modelo) y http://localhost:8001 (agente). Se pueden cambiar con MODEL_API_TARGET y AGENT_API_TARGET.

## Docker

Desde la raiz:

```bash
docker compose -f docker/docker-compose.yaml config
docker compose -f docker/docker-compose.yaml up --build
```

Abre http://localhost:8080. Nginx enruta /api/model/* a inferencia y /api/agent/* al asistente. No se requiere CORS.

No colocar claves privadas en variables VITE_: se incluyen en el bundle del navegador.
