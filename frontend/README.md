# Andes 3 km · frontend

Web de una sola página (sin login) que usa la API de [backend/app_model](../backend/app_model/README.md). Toma el GFS real de 27 km y lo envía al
ensamble v10b, que devuelve mapas tipo WRF de 3 km. Los resultados se ven sobre un terreno 3D de la Cordillera
Blanca.

## Levantar (Docker, recomendado)

Desde la raíz del repositorio:

```bash
docker compose -f docker/docker-compose.yaml up -d --build   # todo el stack
# o solo el front, si model-api ya está corriendo:
docker compose -f docker/docker-compose.yaml up -d --build --no-deps frontend
```

Abre <http://localhost:3000>. nginx sirve la web y reenvía `/api/*` a `http://model-api:8000/*`. El navegador habla
con la API por el mismo origen, así que no hace falta CORS.

Comprobación rápida: `curl localhost:3000/healthz` y `curl localhost:3000/api/health`.

## Desarrollo (sin Node en el host)

```bash
docker run --rm -v "$PWD/frontend":/app -w /app node:22-alpine npm install
docker run --rm -v "$PWD/frontend":/app -w /app node:22-alpine npm run build   # tsc -b && vite build
```

`npm run dev` (Vite, puerto 5173) usa el mismo proxy `/api` hacia `VITE_API_TARGET` (por defecto
`http://localhost:8000`).

## Cómo funciona

1. **Escenario.** Eliges un día D de jul–ago 2024; solo se habilitan los días con ventana completa. El front arma
   `gfs.start_time = D-1 12Z` y los 49 frames horarios con el cubo GFS de prueba (`public/data/gfs_test.bin`). En
   "Avanzado" puedes subir tu propio JSON; se valida que traiga frames de 17×13.
2. **Horas.** Las 9 horas de D 00Z a D+1 00Z. Si eliges todas, se omite `target_times`.
3. **Ajustes "¿Y si…?".** ΔT, una noche más fría, multiplicadores de HR y de viento, y el modo completo o rápido
   cuando `/v1/model` lo ofrece.
4. **Predecir.** Llama a `POST /v1/forecasts`. El historial guarda los últimos 8 pronósticos en localStorage, y
   desde ahí puedes abrir cada uno (`GET`) o borrarlo (`DELETE`).
5. **Resultados.** Terreno 3D con las vistas GFS 27 km, IA 3 km y comparación, la hora seleccionada, flechas de
   viento e indicadores clave. A la izquierda, el punto elegido con sus gráficos de temperatura, humedad y viento.

6. **Asistente (columna derecha).** Chat con el agente de `app/` a través de `/agent/` (nginx sin buffer para SSE).
   - Las respuestas llegan token a token desde `POST /agent/v1/chat/stream` (fetch + ReadableStream), con chips de
     las herramientas en vivo ("Consultando riesgo de helada…"), botón para detener y la latencia al final.
   - Cada pregunta lleva el objeto `context` (forecast_id, día, hora, lugar, lat/lon, actividad y un resumen); en
     pantalla solo se ve el texto del usuario y la etiqueta "con contexto del pronóstico".
   - "Obtener recomendación": eliges una actividad (nombres de `/api/v1/activities`) y el agente calcula las mejores
     horas para el lugar y el día en pantalla.
   - "Conversaciones": lista los hilos de este navegador (`GET /agent/v1/threads?client_id=`), permite reabrirlos,
     borrarlos y crear uno nuevo; al recargar se reabre el último. El `client_id` es aleatorio y vive en localStorage.

## Prueba E2E

`e2e/smoke.spec.ts` recorre la app en vivo a 1440×900: predice el 10 jul 2024, revisa el terreno, el punto y el
"¿Y si…?", y en el chat comprueba el streaming (el texto crece y aparecen los chips), "Obtener recomendación",
el historial (nueva, listar, reabrir, borrar, recargar) y que no haya scroll de página. Borra los pronósticos y los
hilos que crea.

```bash
docker run --rm --network host -e SHOTS=/shots -v "$PWD/frontend/e2e":/e2e -v /tmp/shots:/shots -w /e2e \
  mcr.microsoft.com/playwright:v1.65.2-noble sh -c "npm ci --no-audit --no-fund && npx playwright test"
```

## Estructura

| Carpeta | Contenido |
|---|---|
| `src/api/` | Cliente tipado de la API, sus tipos y la detección de funciones (`/openapi.json`, `/v1/model`) |
| `src/data/` | Carga del cubo GFS, la malla (DEM 70×35) y los lugares; arma el cuerpo del POST |
| `src/state/` | Store (context + reducer), selectores (mallas → `Float32Array`) y acciones de pronóstico |
| `src/components/` | `layout/` (barra, héroe 3D), `inputs/` (pasos 1–3, Predecir, historial), `terrain/`, `panels/`, `charts/` |
| `public/data/` | Activos generados con `scripts/export_assets.py` |
