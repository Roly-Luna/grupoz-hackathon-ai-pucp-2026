# SALLQA · explorador de microclima andino

Interfaz web para explorar las estimaciones del modelo de downscaling de la Cordillera Blanca. La pantalla principal presenta la salida como una grilla WRF de 70 × 35 celdas: temperatura, humedad relativa o velocidad del viento.

## Alcance de la vista

- La fila 0 corresponde al sur; la fila 69, al norte. La columna 0 está al oeste.
- Cada celda muestra una estimación del modelo. La selección funciona con mouse, pantalla táctil y flechas del teclado.
- Temperatura se expresa en °C, humedad relativa en porcentaje y viento en m/s.
- La API actual entrega índices de fila y columna, pero no devuelve coordenadas, límites geográficos ni el DEM. La interfaz evita dibujar pines o altitudes inventados y no presenta la grilla como un mapa de parcelas.
- La rama actual usa el conjunto histórico de evaluación de 2024. La aplicación no es un pronóstico en tiempo real ni emite alertas agrícolas. El modo de simulación muestra datos sintéticos solo para revisar la interfaz.

Para mostrar un mapa geográfico real será necesario exponer desde el backend latitud, longitud y elevación de cada celda mediante los campos estáticos del modelo (`static.npz`). Después se podrá superponer la grilla a un mapa base o construir una vista 3D fiel al relieve.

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
    └── app.js              # Estado, formulario, historial, chat y accesibilidad
```

## APIs

Nginx enruta las peticiones desde `/api/model/*` y `/api/agent/*` hacia los microservicios FastAPI:

| Ruta | Función |
| --- | --- |
| `GET /api/model/health` | Estado del modelo y la base de datos |
| `GET /api/model/v1/model` | Versión del modelo y rango de fechas disponible |
| `POST /api/model/v1/predictions` | Calcula y guarda la estimación solicitada |
| `GET /api/model/v1/predictions/{id}` | Recupera una estimación guardada |
| `POST /api/agent/v1/chat` | Envía una consulta al asistente climático |

## Ejecutar

Desde la raíz del repositorio:

```bash
docker compose -f docker/docker-compose.yaml up --build -d
```

Abrir <http://localhost:8080>.
