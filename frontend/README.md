# Andes 3 km · frontend

Web de una sola página (sin login) que usa la API de `app_modelo/`. Toma el GFS real de 27 km y lo envía al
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
5. **Resultados.** Terreno 3D con las vistas GFS 27 km, IA 3 km y comparación, la hora seleccionada y flechas de
   viento. Las pestañas muestran los mapas PNG, la serie de un punto, alertas, recomendaciones por actividad,
   probabilidad de helada (solo si la API la expone) y la ficha del modelo.

## Estructura

| Carpeta | Contenido |
|---|---|
| `src/api/` | Cliente tipado de la API, sus tipos y la detección de funciones (`/openapi.json`, `/v1/model`) |
| `src/data/` | Carga del cubo GFS, la malla (DEM 70×35) y los lugares; arma el cuerpo del POST |
| `src/state/` | Store (context + reducer), selectores (mallas → `Float32Array`) y acciones de pronóstico |
| `src/components/` | `layout/` (barra, héroe 3D), `inputs/` (pasos 1–3, Predecir, historial), `terrain/`, `panels/`, `charts/` |
| `public/data/` | Activos generados con `scripts/export_assets.py` |
