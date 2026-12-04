# Clima Claro · explorador de microclima andino

Interfaz web para explorar las estimaciones del modelo de downscaling de la Cordillera Blanca. La pantalla presenta la salida como una grilla WRF de 70 × 35 celdas en 2D o sobre el relieve real en 3D.

## Alcance de la vista

- La fila 0 corresponde al sur; la fila 69, al norte. La columna 0 está al oeste.
- Cada celda muestra una estimación del modelo. La selección funciona con mouse, pantalla táctil y flechas del teclado.
- Temperatura se expresa en °C, humedad relativa en porcentaje y viento en m/s.
- El endpoint `GET /v1/grid` devuelve los ejes geográficos y el DEM que el modelo ya carga de `static.npz`. El 3D se dibuja con WebGL nativo: no requiere API de mapas, clave externa ni otra imagen Docker.
- La vista 3D permite rotar el terreno y acercarse o alejarse; seleccionar una zona activa la celda más cercana de la grilla.
- La vista 2D es HiDPI, permite zoom con rueda/pellizco, desplazamiento, teclado y controles `+`, `−` y `Ver toda la grilla`.
- El flujo de viento es opcional y usa únicamente las componentes U/V del modelo; puede activarse o apagarse y respeta `prefers-reduced-motion`. No se inventan lluvia, nieve ni alertas.
- El informe PDF resume mínimos, promedios y máximos del resultado, muestra la celda activa y explica sus límites. Si se consultó una sola celda, avisa que esos valores no representan toda la zona.
- El chat presenta negritas, listas, encabezados, código y enlaces web de forma legible. Oculta nombres y argumentos internos de herramientas.
- La rama actual usa el conjunto histórico de evaluación de 2024. La aplicación no es un pronóstico en tiempo real ni emite alertas agrícolas. Todas las predicciones visibles vienen de la API del modelo; no existe un modo de simulación ni datos sintéticos en el frontend.

Si falta `static.npz`, la grilla 2D y las predicciones siguen funcionando, pero se deshabilita el modo 3D y no aparecen coordenadas ni altitud.

## Estructura

```text
frontend/
├── Dockerfile
├── nginx.conf
├── index.html            # Interfaz accesible en español
├── css/
│   └── styles.css        # Tema claro/oscuro y diseño adaptable
└── js/
    ├── api.js            # Cliente HTTP para las APIs
    ├── climate-grid.js       # Explorador Canvas 2D de la grilla WRF
    ├── terrain-3d.js         # Relieve interactivo WebGL basado en el DEM
    └── app.js              # Estado, formulario, historial, chat y accesibilidad
```

## APIs

Nginx enruta las peticiones desde `/api/model/*` y `/api/agent/*` hacia los microservicios FastAPI:

| Ruta | Función |
| --- | --- |
| `GET /api/model/health` | Estado del modelo y la base de datos |
| `GET /api/model/v1/model` | Versión del modelo y rango de fechas disponible |
| `GET /api/model/v1/grid` | Coordenadas y DEM real de la grilla 70 × 35 |
| `POST /api/model/v1/predictions` | Calcula y guarda la estimación solicitada |
| `GET /api/model/v1/predictions/{id}` | Recupera una estimación guardada |
| `POST /api/agent/v1/chat` | Envía una consulta al asistente climático como JSON |
| `POST /api/agent/v1/chat/stream` | Envía la respuesta del asistente como eventos SSE progresivos |

## Ejecutar

### Requisitos

- Docker Engine con Compose v2.
- Un archivo `.env` en la raíz con las credenciales de Supabase y `GOOGLE_API_KEY`.
- El bundle completo del modelo en `backend/app_model/artifacts/`: `manifest.json`, checkpoints, `ridge_full.npz`, `data/static.npz` y `data/test.npz`. Este último nombre es el artefacto histórico de entradas GFS del desafío; se usa únicamente como entrada meteorológica para la inferencia y no contiene predicciones simuladas ni salidas del frontend.

El modelo necesita esas entradas GFS para producir una predicción. No es correcto eliminar toda la carpeta `data`: `static.npz` contiene la malla/DEM y el NPZ GFS contiene las condiciones de entrada. Lo que no se usa es `train.npz`, `sample_submission.csv` o cualquier generador de valores ficticios.

Desde la raíz del repositorio:

```bash
docker compose -f docker/docker-compose.yaml config
docker compose -f docker/docker-compose.yaml up --build -d
```

Abrir <http://localhost:8080>.

Comprobar la integración completa:

```bash
docker compose -f docker/docker-compose.yaml ps
curl http://localhost:8080/api/model/health
curl http://localhost:8080/api/agent/health
curl http://localhost:8080/api/model/v1/model
curl -X POST http://localhost:8080/api/model/v1/predictions \
  -H 'Content-Type: application/json' \
  -d '{"valid_times":["2024-07-02T12:00:00Z"],"cells":[{"row":32,"col":16}]}'
```

Los tres contenedores deben aparecer como `healthy`. La última petición devuelve `prediction_id`, el modelo/version usado, unidades, cantidad y los campos `RH`, `T`, `U`, `V`; el frontend consume exactamente ese JSON y persiste/recupera el resultado mediante `GET /api/model/v1/predictions/{prediction_id}`.

Para detener la instalación:

```bash
docker compose -f docker/docker-compose.yaml down
```

El frontend no necesita paquetes npm, claves de mapas ni servicios externos: el 3D y el PDF están incluidos en los archivos servidos por Nginx.
