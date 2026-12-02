# Docker

Esta carpeta alojara la orquestacion principal de los servicios del proyecto.

## Objetivo

- Definir los servicios `model-api` y `agent-api`.
- Crear la red compartida `backend`.
- Configurar healthchecks y dependencias de arranque.
- Mantener los puertos internos de las APIs fuera de la exposicion publica cuando el acceso se realice a traves de Nginx.

## Estado actual

`docker-compose.yaml` y el Dockerfile actual son archivos placeholder heredados y no representan una orquestacion funcional de la estructura actual. Las implementaciones de los servicios backend aun deben incorporarse en `../backend/app_model` y `../backend/app_agent`.

## Red compartida

El Compose principal debe declarar una red con nombre fijo para que el frontend pueda unirse como consumidor externo:

```yaml
networks:
  backend:
    name: backend
    driver: bridge
```

El frontend se levanta por separado desde `../frontend/docker-compose.frontend.yaml`.