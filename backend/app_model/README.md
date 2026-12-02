# Model API

Servicio FastAPI que carga el ensamble JADNet + Ridge y genera predicciones de RH, T, U y V para la malla WRF de 70 x 35.

## Endpoints

| Metodo | Ruta | Descripcion |
|---|---|---|
| GET | `/health` | Estado de la API y de la base de datos |
| GET | `/v1/model` | Metadatos, variables, unidades y horas disponibles |
| POST | `/v1/predictions` | Genera predicciones para horas y celdas solicitadas |
| GET | `/v1/predictions/{prediction_id}` | Recupera una prediccion guardada |

Documentacion: http://localhost:8000/docs

## Artefactos requeridos

El manifiesto `artifacts/manifest.json` referencia archivos que deben existir localmente:

- `artifacts/checkpoints/*.pt`
- `artifacts/ridge_full.npz`
- `artifacts/data/static.npz`
- `artifacts/data/test.npz`

Los NPZ se excluyen de Git. Docker Compose monta toda la carpeta `backend/app_model/artifacts` como volumen de solo lectura. El servicio no puede iniciar si falta alguno de los archivos del manifiesto.

## Configuracion

Lee `DATABASE_HOST`, `DATABASE_USER`, `DATABASE_PASSWORD`, y opcionalmente `DATABASE_PORT`, `DATABASE_NAME`, `DATABASE_POOL_SIZE` desde el archivo `.env` de la raiz. `ARTIFACTS_DIR` puede cambiar la ruta de los artefactos.

## Ejecucion local

Desde `backend/app_model`:

```bash
pip install -r requirements.txt
PYTHONPATH=. uvicorn service.main:app --host 0.0.0.0 --port 8000
```
