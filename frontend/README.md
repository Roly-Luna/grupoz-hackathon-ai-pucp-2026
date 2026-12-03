# SALLQA · explorador de microclima andino

Interfaz web para explorar las estimaciones del modelo de downscaling de la Cordillera Blanca. La pantalla presenta la salida como una grilla WRF de 70 × 35 celdas en 2D o sobre el relieve real en 3D.

## Alcance de la vista

- La fila 0 corresponde al sur; la fila 69, al norte. La columna 0 está al oeste.
- Cada celda muestra una estimación del modelo. La selección funciona con mouse, pantalla táctil y flechas del teclado.
- Temperatura se expresa en °C, humedad relativa en porcentaje y viento en m/s.
- El endpoint `GET /v1/grid` devuelve los ejes geográficos y el DEM que el modelo ya carga de `static.npz`. El 3D se dibuja con WebGL nativo: no requiere API de mapas, clave externa ni otra imagen Docker.
- La vista 3D permite rotar el terreno y acercarse o alejarse; seleccionar una zona activa la celda más cercana de la grilla.
- El informe PDF resume mínimos, promedios y máximos del resultado, muestra la celda activa y explica sus límites. Si se consultó una sola celda, avisa que esos valores no representan toda la zona.
- El chat presenta negritas, listas, encabezados, código y enlaces web de forma legible. Oculta nombres y argumentos internos de herramientas.
- La rama actual usa el conjunto histórico de evaluación de 2024. La aplicación no es un pronóstico en tiempo real ni emite alertas agrícolas. El modo de simulación muestra datos sintéticos solo para revisar la interfaz.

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
| `POST /api/agent/v1/chat` | Envía una consulta al asistente climático |

## Ejecutar

Desde la raíz del repositorio:

```bash
docker compose -f docker/docker-compose.yaml up --build -d
```

Abrir <http://localhost:8080>.

El frontend no necesita paquetes npm, claves de mapas ni servicios externos: el 3D y el PDF están incluidos en los archivos servidos por Nginx.
