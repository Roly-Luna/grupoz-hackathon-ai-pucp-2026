# hackathon-ai-pucp-2026
# aGREGAR ESTO> brew install supabase/tap/supabase
## Setup
- For MacOS
run `./install_uv.sh`
- For Widows
run `bash install_uv.sh`

Luego: `uv sync` y coloca `train.npz`, `test.npz`, `static.npz` y `sample_submission.csv` en `data/`.

## Servicios (Docker Compose)

Hay dos APIs que comparten la red `backend` y guardan todo en Supabase:

| Servicio | Puerto | Carpeta | Qué hace |
|---|---|---|---|
| `model-api` | 8000 | [backend/app_model](backend/app_model/README.md) | API de downscaling v10b; acepta GFS y devuelve pronósticos, mapas y productos. |
| `agent-api` | 8001 | [backend/app_agent](backend/app_agent/README.md) | Agente conversacional (deepagents + LLM) que consume `model-api`. |

```mermaid
flowchart LR
    User -->|POST /v1/chat| Agent[agent-api :8001]
    Agent -->|tool: POST /v1/forecasts| Model[model-api :8000]
    Agent -->|memory + conversations| DB[(Supabase Postgres)]
    Model -->|predictions| DB
    Agent -->|prompt| LLM[LLM provider]
```

### 1. Variables de entorno

```bash
cp .env.example .env   # luego completa los valores
```

Las credenciales se leen sólo del `.env`, que no se versiona: `DATABASE_HOST`, `DATABASE_USER`, `DATABASE_PASSWORD`, `AGENT_MODEL` y `GOOGLE_API_KEY`. Para la base usa el **session pooler** de Supabase (Dashboard → Connect → Session pooler, puerto 5432): la conexión directa sólo funciona por IPv6.

### 2. Levantar y ver logs

Con Docker Desktop abierto, desde la raíz del repo:

```bash
docker compose -f docker/docker-compose.yaml up --build -d
docker compose -f docker/docker-compose.yaml ps              # estado (healthy cuando están listos)
docker compose -f docker/docker-compose.yaml logs -f
```

El comando `up` sin nombres de servicio levanta todo el stack definido en Compose: `model-api`, `agent-api` y `frontend`. El frontend queda en http://localhost:3000; `agent-api` espera a que `model-api` esté healthy mientras se carga el modelo.

### 3. Probar

```bash
curl -s localhost:8000/health
curl -s localhost:8001/health
curl -s -X POST localhost:8001/v1/chat -H 'content-type: application/json' \
  -d '{"thread_id": "demo-1", "message": "¿Qué temperatura predice el modelo para 2024070212_10_20?"}'
```

La documentación interactiva está en http://localhost:8000/docs y http://localhost:8001/docs.

### Comandos útiles

```bash
# Alias opcional para no repetir el archivo
alias dc='docker compose -f docker/docker-compose.yaml'

dc logs -f agent-api                 # logs de un solo servicio
dc logs --tail 100 model-api         # últimas 100 líneas
dc restart agent-api                 # reiniciar un servicio (p. ej. tras cambiar .env)
dc up --build -d agent-api           # reconstruir sólo el agente tras cambiar su código
dc exec agent-api sh                 # shell dentro del contenedor
dc stop                              # detener sin borrar
dc down                              # detener y borrar contenedores y red (los datos siguen en Supabase)
docker system df                     # espacio usado por imágenes y caché
```

## JADNet: downscaling GFS → WRF (Cordillera Blanca)

U-Net residual con GroupNorm, SiLU, self-attention y FiLM (día del año + hora). Basada en JADNet (Cui et al., 2026). Aprende el residuo estandarizado `WRF − GFS bilineal` de RH, T, U y V sobre la malla WRF de 70×35. La arquitectura, el preprocesamiento y las decisiones están en [docs/jadnet_architecture.md](docs/jadnet_architecture.md).

| Carpeta | Contenido |
|---|---|
| [jadnet/data](jadnet/data) | carga, interpolación bilineal, split cronológico, normalización (solo train), `Dataset` |
| [jadnet/models](jadnet/models) | JADNet (bloques FiLM, atención, embedding temporal) |
| [jadnet/training](jadnet/training) | loss, optimizador/scheduler, early stopping, checkpoints, `Trainer` |
| [jadnet/evaluation](jadnet/evaluation) | skill score oficial, baselines, inferencia, `submission.csv`, figuras |
| [configs/jadnet.yaml](configs/jadnet.yaml) | todos los hiperparámetros (validados con Pydantic) |
| [modal_app](modal_app) | entrenamiento e inferencia en GPU T4 de Modal |
| [tests](tests) | tests unitarios |

### Configuración

- Experimentos: [configs/jadnet.yaml](configs/jadnet.yaml). Cualquier valor se sobreescribe con `seccion.clave=valor` (YAML), por ejemplo `training.epochs=1 'data.context_offsets=[0]'`. Las claves desconocidas o los valores inválidos fallan antes de entrenar.
- Entorno: variables `JADNET_*` o el archivo `.env` (`JADNET_DATA_DIR`, `JADNET_ARTIFACTS_DIR`, `JADNET_MLFLOW_TRACKING_URI`, `JADNET_DEVICE`). Modal usa `MODAL_TOKEN_ID`/`MODAL_TOKEN_SECRET` del `.env` o el perfil activo (`modal profile activate <perfil>`).

```bash
uv run python -m jadnet.cli validate --set training.epochs=1   # valida config + datos
uv run pytest                                                  # tests
```

### Entrenar en Modal (GPU T4)

```bash
# 1. Subir datos al volumen jadnet-data (una vez)
uv run modal run -m modal_app.upload_data

# 2. Prueba rápida: 1 época -> métricas de validación + submissions/<run>.csv
uv run modal run -m modal_app.train --overrides "training.epochs=1"

# 3. Entrenamiento completo (60 épocas máx., early stopping patience=8), sin bloquear la terminal
uv run modal run --detach -m modal_app.train

# Variantes
uv run modal run --detach -m modal_app.train --overrides "data.context_offsets=[0] data.use_coarse_gfs=false"  # JADNet original
uv run modal run --detach -m modal_app.train --overrides "model.use_doy=false"              # ablación DoY
uv run modal run --detach -m modal_app.train --overrides "training.full_data=true training.epochs=30"  # fit final con todo train

# Sweeps (varias variantes en serie en un contenedor, comparten mlflow.db) y ensembles: configs/sweep_v2.yaml
uv run modal run --detach -m modal_app.sweep --phase phase1
```

Cada run se llama `{name}_k{nº horas GFS}{g si usa el dominio GFS completo}_c{canales}_bs{batch}_lr{lr}_ep{epochs}_s{seed}[_full]_{YYYYmmdd-HHMMSS UTC}` y guarda en el volumen `jadnet-artifacts`, dentro de `runs/<run>/`: `checkpoints/best.pt` (pesos EMA de la mejor época en validación), `checkpoints/last.pt`, `submission.csv`, `predictions.npz` (predicciones de val y test, para ensembles), `config_resolved.yaml`, `environment.json` y `summary.json`.

Ensemble local de runs descargados: `uv run python -m jadnet.cli ensemble --runs /tmp/jadnet-artifacts/runs/<a> /tmp/jadnet-artifacts/runs/<b> --output submissions/ens.csv`.

### Logs

```bash
uv run modal app list                    # apps activas / recientes (copia el App ID, ap-...)
uv run modal app logs <app-id>           # stream de logs (una línea por época: loss, skill, RMSE por variable)
uv run modal app stop <app-id>           # detener un entrenamiento detached
```

### MLflow (local)

El volumen se monta en `/tmp/jadnet-artifacts` dentro del contenedor. Descargándolo a la misma ruta local, las rutas de artefactos de MLflow resuelven igual:

```bash
uv run modal volume get --force jadnet-artifacts / /tmp/jadnet-artifacts
uv run mlflow ui --backend-store-uri sqlite:////tmp/jadnet-artifacts/mlflow.db --port 5000
```

En MLflow se registran:
- **Overview:** descripción del run, params (config completa aplanada, tamaños del split, nº de parámetros), tags `env.*` (versiones, GPU, commit) y **Datasets** (train / validation / test con digest y schema).
- **Model metrics:** por época `train/loss`, `train/eval_loss`, `train/skill_score`, `val/loss`, `val/skill_score`, `val/rmse_*`, `val/ratio_*`, `generalization_gap`, `best/skill_score`, `lr`; por paso `step/train_loss` y `step/lr`; `baseline_*`; `final/*` (best.pt re-evaluado en train y val); `test_pred/*` (chequeo de deriva en test, que no tiene etiquetas).
- **System metrics:** CPU, RAM, disco y GPU (utilización, memoria, potencia).
- **Artifacts:** `figures/learning_curves.png` (se actualiza cada época: loss train vs val, skill train vs val con baselines, ratio por variable, lr), `figures/val_error_by_hour.png`, `figures/val_rmse_maps.png`, ejemplos de validación, `tables/val_error_by_hour.json`, submission, config y entorno.
- **Models:** modelo `pyfunc` (pesos de la mejor época + `static.npz` + código) registrado como `jadnet-downscaler`, con signature e input example; sus métricas `final/*` quedan enlazadas al modelo y al dataset de validación.

```python
import mlflow
mlflow.set_tracking_uri("sqlite:////tmp/jadnet-artifacts/mlflow.db")
model = mlflow.pyfunc.load_model("models:/jadnet-downscaler/<versión>")
wrf = model.predict({"gfs": gfs, "time": time})  # gfs (B, k, 17, 13, 4) crudo, time (B, 2) [DoY, hora] -> (B, 70, 35, 4)
```

Nota: `mlflow.db` vive en el volumen y cada contenedor lo copia al empezar y lo devuelve al terminar (SQLite no admite escritores concurrentes sobre el volumen). Lanza los runs en serie (`modal_app.sweep`), no en paralelo.

### Inferencia

```bash
# En Modal, desde un checkpoint del volumen -> submissions/<run>_best.csv
uv run modal run -m modal_app.inference --run-name <run_name> [--checkpoint last.pt]

# Local (CPU/MPS), desde un checkpoint descargado
uv run python -m jadnet.cli predict --checkpoint /tmp/jadnet-artifacts/runs/<run>/checkpoints/best.pt --output submissions/local.csv
```

Antes de escribir el CSV se valida que los ids y su orden coincidan exactamente con `sample_submission.csv` (264 horas × 2450 píxeles) y que no haya NaN.

### Entrenamiento local (opcional)

```bash
uv run python -m jadnet.cli train --set training.epochs=1 training.num_workers=0
```