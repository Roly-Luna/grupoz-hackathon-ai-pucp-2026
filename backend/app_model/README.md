# Model API

Servicio backend de inferencia para el modelo de downscaling de GrupoZ.

## Responsabilidad

- Cargar el bundle de inferencia entrenado.
- Recibir entradas GFS y contexto temporal.
- Ejecutar el modelo JADNet/ensemble.
- Devolver RH, T, U y V en la malla de alta resolucion.
- Validar entradas y salidas y exponer su estado de salud.

## Estado del repositorio

Esta carpeta contiene actualmente el README y un Dockerfile placeholder. La implementacion Python de la API de inferencia todavia no esta presente en esta rama. No se debe construir ni desplegar el contenedor hasta incorporar el predictor, schemas, dependencias y artefactos necesarios.

## Contrato previsto

- Health check: `GET /health`.
- Predicciones: endpoint por definir con el schema real de inferencia.
- El frontend lo consume mediante `/api/model/` a traves de Nginx.

No se deben mostrar metricas meteorologicas en el frontend hasta conectar este servicio.