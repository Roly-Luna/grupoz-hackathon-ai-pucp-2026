# Clima Claro

Explorador de microclima andino para equipos de extensión agrícola, asesoría técnica e investigación. Permite comparar estimaciones históricas del modelo de downscaling sobre la Cordillera Blanca y decidir qué sectores podrían merecer observación o medición local.

> **Límite importante:** la aplicación usa datos históricos de evaluación de 2024. No es un pronóstico en tiempo real, una alerta oficial, una estación meteorológica ni una recomendación agronómica. Una celda de aproximadamente 3 km no representa una parcela.

## Qué incluye

- **Explorador histórico:** temperatura, humedad relativa y viento (U/V) en una grilla WRF de 70 × 35 celdas.
- **Vista 2D:** canvas HiDPI, selección con mouse/táctil/teclado, zoom 100–400 %, rueda centrada en el puntero, desplazamiento y botón `Ver toda`.
- **Viento:** flechas estáticas opcionales y flujo animado opcional derivado únicamente de U/V. Respeta `prefers-reduced-motion`; no inventa lluvia, nieve ni alertas.
- **Vista 3D:** WebGL con el DEM real cargado por la API, selección enlazada, rotación y zoom de cámara. La altura es elevación; el color es la variable climática seleccionada.
- **Chat:** asistente en español con memoria persistente y respuesta SSE progresiva; no muestra trazas internas ni datos simulados.
- **PDF directo:** `Informe PDF` descarga un archivo `.pdf` con la grilla 2D, vista 3D, metadatos y límites de interpretación. No abre ventana de impresión.

## Arquitectura real

```text
frontend/                    HTML, CSS y JavaScript modular servido por Nginx
├── js/app.js                estado, flujo de UI, chat y exportación
├── js/api.js                cliente HTTP y SSE
├── js/climate-grid.js       canvas 2D HiDPI, zoom, pan y viento
└── js/terrain-3d.js         WebGL y DEM real

backend/app_model/           FastAPI de inferencia JADNet + Ridge
backend/app_agent/           FastAPI del agente LangGraph
docker/docker-compose.yaml   model-api, agent-api y frontend
```

El frontend no usa React ni TypeScript. Nginx enruta `/api/model/*` a `model-api:8000` y `/api/agent/*` a `agent-api:8001`.

## APIs comprobadas

| Método | Ruta | Propósito |
|---|---|---|
| GET | `/api/model/health` | Salud del modelo y base de datos |
| GET | `/api/model/v1/model` | Versión, variables y rango histórico |
| GET | `/api/model/v1/grid` | Ejes geográficos y DEM real 70 × 35 |
| POST | `/api/model/v1/predictions` | Ejecutar inferencia y persistir resultado |
| GET | `/api/model/v1/predictions/{id}` | Recuperar inferencia persistida |
| POST | `/api/agent/v1/chat` | Chat como JSON |
| POST | `/api/agent/v1/chat/stream` | Chat como eventos SSE progresivos |

## Requisitos y configuración

- Docker Engine con Compose v2.
- `.env` en la raíz con las variables reales de Supabase y `GOOGLE_API_KEY`; no incluir valores secretos en documentación.
- Bundle local en `backend/app_model/artifacts/`: manifiesto, checkpoints, `ridge_full.npz`, `data/static.npz` y el insumo GFS indicado por el manifiesto.

El servicio necesita el insumo meteorológico GFS y `static.npz` para inferir; no son datos simulados del frontend. No se usa `train.npz` ni `sample_submission.csv` para las predicciones servidas.

## Levantar con Docker

Desde la raíz:

```bash
docker compose -f docker/docker-compose.yaml config
docker compose -f docker/docker-compose.yaml up --build -d --force-recreate
docker compose -f docker/docker-compose.yaml ps
```

Abrir <http://localhost:8080>.

Pruebas rápidas:

```bash
curl http://localhost:8080/api/model/health
curl http://localhost:8080/api/agent/health
curl http://localhost:8080/api/model/v1/grid
curl -X POST http://localhost:8080/api/model/v1/predictions \
  -H 'Content-Type: application/json' \
  -d '{"valid_times":["2024-07-02T12:00:00Z"],"cells":[{"row":32,"col":16}]}'
```

Para detener los servicios:

```bash
docker compose -f docker/docker-compose.yaml down
```

## Fuentes, privacidad y límites

- Las predicciones proceden del bundle del modelo y de sus entradas históricas; no se mezclan con una fuente meteorológica actual.
- Open-Meteo no está activado en esta versión: no se solicita geolocalización ni se presentan condiciones actuales fabricadas. Puede evaluarse después como contexto separado, con atribución CC BY 4.0, límites de uso y compatibilidad con los términos no comerciales.
- El DEM y las coordenadas se muestran solo cuando `/v1/grid` está disponible. Sin WebGL se conserva la vista 2D.
- Los resultados deben contrastarse con estaciones, sensores, conocimiento local y trabajo de campo antes de una decisión operativa.

## Verificación realizada

- Compose reconstruido y recreado; `model-api`, `agent-api` y `frontend` alcanzan `healthy`.
- `GET /v1/model`, `GET /v1/grid`, healthchecks y creación/recuperación de predicciones probados.
- Streaming SSE probado con eventos `token` y `complete`.
- Sintaxis JavaScript validada para `app.js` y `climate-grid.js`; sintaxis Python validada dentro de los contenedores.
- La descarga directa del PDF usa `Blob` + enlace temporal con `download`, incluye imágenes 2D/3D y no llama a `window.open` ni `window.print` desde el flujo activo.

Para conocer la guía completa de usuario y los comandos detallados del frontend, consulta [frontend/README.md](frontend/README.md). La especificación de producto está en [docs/BRIEF_CODEX_CLIMA_CLARO.md](docs/BRIEF_CODEX_CLIMA_CLARO.md).
