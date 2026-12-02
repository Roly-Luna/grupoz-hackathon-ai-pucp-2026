# Agent API

Servicio backend responsable de la experiencia conversacional de Andes Intelligence.

## Responsabilidad

- Exponer endpoints HTTP para el asistente.
- Recibir preguntas del usuario y consultar el servicio del modelo mediante herramientas.
- Devolver respuestas basadas en resultados reales, sin inventar variables meteorologicas.
- Gestionar configuracion y credenciales desde variables de entorno.

## Estado del repositorio

Esta carpeta contiene actualmente el README y un Dockerfile placeholder. La implementacion Python del agente todavia no esta presente en esta rama. No se debe construir ni desplegar el contenedor hasta incorporar el codigo de la API, sus dependencias y sus schemas.

## Contrato previsto

- Health check: `GET /health`.
- Chat: `POST /v1/chat`, con `thread_id` y `message`.
- El frontend lo consume mediante `/api/agent/` a traves de Nginx.

El contrato final debe ajustarse a los schemas reales del servicio cuando se incorpore la implementacion.