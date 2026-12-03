# Frontend · CORDILLERA (Downscaling 3 km & Agente Climático)

Interfaz web construida en **HTML5, CSS3 (tema claro y oscuro) y JavaScript (ES Modules + Three.js)** que conecta los microservicios FastAPI (`model-api` en `:8000` y `agent-api` en `:8001`) y su persistencia en **Supabase PostgreSQL**.

## Estructura de la carpeta `frontend/`

```text
frontend/
├── Dockerfile        # Imagen ligera nginx:1.27-alpine con HEALTHCHECK (/health)
├── nginx.conf        # Servidor estático + Proxy inverso (/api/model/* y /api/agent/*)
├── index.html        # Interfaz principal con visualización 3D, tema claro/oscuro y copiloto IA
├── css/
│   └── styles.css    # Tokens visuales para tema claro y tema oscuro
├── js/
│   ├── api.js        # Cliente HTTP hacia FastAPI + modo respaldo opcional
│   ├── terrain3d.js  # Renderizado 3D interactivo de la malla WRF (70 × 35) y vectores U/V
│   └── app.js        # Lógica de estado, historial de Supabase y cambio de tema
└── README.md
```

## Conexión con las APIs y Supabase

Nginx actúa como *reverse proxy* en el puerto `8080` dentro de la red `backend` de `docker/docker-compose.yaml`:

| Ruta en Frontend | Destino Interno Docker | Función |
| :--- | :--- | :--- |
| `GET /api/model/health` | `http://model-api:8000/health` | Verifica disponibilidad del modelo y conexión a Supabase |
| `GET /api/model/v1/model` | `http://model-api:8000/v1/model` | Obtiene rango de fechas válidas y metadata del modelo |
| `POST /api/model/v1/predictions` | `http://model-api:8000/v1/predictions` | Ejecuta el blend (6 U-Net + Ridge), persiste en Supabase y renderiza la malla `70 × 35` |
| `GET /api/model/v1/predictions/{id}` | `http://model-api:8000/v1/predictions/{id}` | Recupera predicciones previas guardadas en `prediction_requests` |
| `POST /api/agent/v1/chat` | `http://agent-api:8001/v1/chat` | Envía consultas al agente LangGraph con memoria persistente (`thread_id`) en Supabase |

## Comandos para ejecutar

Desde la raíz del repositorio:

```bash
# Levantar todo el stack (Model API + Agent API + Frontend)
docker compose -f docker/docker-compose.yaml up --build -d

# Reconstruir únicamente el contenedor frontend tras editar HTML/CSS/JS
docker compose -f docker/docker-compose.yaml up --build -d --no-deps frontend
```

Abrir en el navegador: **http://localhost:8080**
