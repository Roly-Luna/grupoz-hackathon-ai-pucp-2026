# Training

Esta carpeta organiza el trabajo de experimentacion, validacion, analisis y artefactos del modelo.

## Estructura

- `analysis/`: analisis y evaluaciones exploratorias.
- `experiments/`: experimentos especificos.
- `notebooks/`: notebooks de investigacion.
- `tests/`: pruebas automatizadas.
- `artifacts/checkpoints/`: checkpoints guardados.
- `artifacts/reports/`: reportes de ejecuciones.
- `artifacts/mlruns/`: datos locales de seguimiento MLflow.

## Componentes de ejecucion

Los paquetes `jadnet/` y `modal_app/` permanecen en la raiz por ahora. El proyecto los importa desde esas rutas y los comandos de Modal hacen referencia a `modal_app`. Moverlos requiere adaptar el empaquetado, imports, rutas y configuracion de despliegue; se hara en una migracion separada para no romper el entrenamiento.

## Comandos

Desde la raiz del repositorio:

```bash
uv sync
uv run pytest training/tests
uv run python -m jadnet.cli validate --config configs/jadnet.yaml
```

Los datos de Kaggle, credenciales y archivos locales de gran tamano no deben versionarse.
