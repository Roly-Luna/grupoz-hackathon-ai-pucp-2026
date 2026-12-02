# Frontend — Andes Intelligence

Interfaz web estatica para explorar las predicciones meteorologicas de GrupoZ. Se sirve con **Nginx Alpine** en el puerto **8080** y utiliza un proxy inverso para comunicarse con las APIs sin exponer sus puertos internos al navegador.

## Estructura

```text
frontend/
├── Dockerfile
├── README.md
├── docker-compose.frontend.yaml
├── nginx.conf
├── index.html
├── css/styles.css
└── js/app.js
```

## Requisitos de red

El Compose principal debe crear una red Docker compartida con nombre exacto `backend`, y los servicios deben llamarse `model-api` y `agent-api`:

```yaml
networks:
  backend:
    name: backend
    driver: bridge
```

Los contenedores de ambas APIs deben estar conectados a esa red. El Compose del frontend la declara como externa y no intenta crearla.

## Levantar

Desde esta carpeta, despues de iniciar el Compose principal:

```bash
docker compose -f docker-compose.frontend.yaml up --build -d
docker compose -f docker-compose.frontend.yaml ps
docker compose -f docker-compose.frontend.yaml logs -f frontend
```

Abrir http://localhost:8080.

Para detener:

```bash
docker compose -f docker-compose.frontend.yaml down
```

## Proxy inverso

| Ruta del navegador | Servicio interno |
|---|---|
| `/api/model/*` | `model-api:8000/*` |
| `/api/agent/*` | `agent-api:8001/*` |

Nginx elimina el prefijo `/api/model/` o `/api/agent/` antes de reenviar la solicitud. Por ejemplo, `/api/agent/health` llega a `http://agent-api:8001/health`.

El navegador solo consume rutas relativas del mismo origen; no necesita conocer los puertos internos ni configurar CORS para estas llamadas.

## Integracion actual y pendientes

- El estado de conectividad consulta `/health` en ambas APIs.
- El formulario del asistente envia `POST /v1/chat` con `thread_id` y `message`.
- La forma exacta de la respuesta del agente debe confirmarse con el schema real de `agent-api`.
- El mapa, las metricas y el pronostico muestran estados vacios hasta conectar endpoints reales. No se incluyen valores meteorologicos ficticios.
- La ruta de predicciones del modelo debe integrarse cuando se confirme el contrato de `model-api`.

## Desarrollo local

Servir los archivos con cualquier servidor estatico desde esta carpeta. Para probar el proxy y las APIs, usar Docker Compose y la red compartida descrita arriba.