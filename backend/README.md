# Backend

El backend se divide en dos servicios independientes:

- `app_model/`: inferencia del modelo de downscaling.
- `app_agent/`: asistente conversacional que consulta el servicio de inferencia.

Ambos servicios deben exponer health checks y compartir la red Docker `backend`. El agente puede invocar al modelo mediante el nombre DNS interno `model-api`, sin usar puertos publicados en el host.

## Estado actual

Las carpetas de ambos servicios contienen documentacion y archivos Docker placeholder, pero aun no incluyen las implementaciones Python de las APIs. Los contratos de endpoints descritos en sus README son objetivos de integracion y deben confirmarse contra los schemas reales.

## Configuracion

Las credenciales y URLs de proveedores externos deben inyectarse mediante variables de entorno. No subir archivos `.env` con secretos al repositorio.