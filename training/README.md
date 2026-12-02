# Training — JADNet

Esta carpeta es el destino de la organizacion del codigo de entrenamiento, evaluacion e inferencia offline del proyecto.

## Componentes que deben quedar aqui

- `jadnet/`: arquitectura, datos, entrenamiento, evaluacion y CLI.
- `modal_app/`: ejecucion de entrenamiento e inferencia en Modal.
- `configs/`: configuraciones de experimentos.
- `notebooks/`: notebooks de exploracion.
- `analysis/` y `experiments/`: analisis y pruebas experimentales.
- `checkpoints/`, `reports/` y `submissions/`: artefactos generados, con los binarios pesados excluidos de Git cuando corresponda.
- `tests/`: pruebas automatizadas.
- `pyproject.toml` y `uv.lock`: entorno reproducible de Python.

## Estado de la migracion

En la rama base, estos componentes todavia estan en la raiz del repositorio. Se mantienen ahi temporalmente porque moverlos sin adaptar el proyecto uv, rutas relativas, configuracion de Modal, imports y comandos documentados puede romper el entrenamiento.

La migracion debe hacerse como un cambio atomico y probarse con `uv sync --locked`, validacion de configuracion y pruebas unitarias antes de eliminar las rutas anteriores.

## Responsabilidad

Training produce los artefactos del modelo. El servicio `backend/app_model` debe consumir un bundle exportado; no debe ejecutar entrenamiento durante el arranque de la API.