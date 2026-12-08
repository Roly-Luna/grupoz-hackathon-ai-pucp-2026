# Andes 3 km: la helada de esta noche, en tu parcela

**Andes 3 km** toma el pronóstico global gratuito (GFS, un número cada 27 km), lo pasa por nuestro modelo de IA y devuelve en segundos el mapa de 3 km que calcularía el modelo físico WRF de la Cordillera Blanca y el Callejón de Huaylas: temperatura, humedad y viento. Con ese mapa responde la pregunta de cada tarde en la puna: **¿va a helar esta noche en mi parcela, y hasta qué hora puedo protegerla?**

- **Para quién:** agricultores y cooperativas de la puna (3500–4500 m) que deciden cada tarde si cubren, riegan o guardan a los animales. También sirve a municipalidades, guías de montaña y operadores de drones.
- **Qué recibe el usuario:** la probabilidad de helada hora por hora en su cuadradito de 3 km, la hora límite para actuar ("Riesgo de helada desde el 08/12 a las 04:00 hora de Lima: prepare la protección antes de esa hora"), alertas por zona y altura, y un asistente que responde en español.
- **Con el GFS de hoy:** el producto baja el pronóstico actual de Open-Meteo (con caché y respaldo si Open-Meteo falla) y lo pasa por **el mismo modelo de nuestra submission de Kaggle** (v10b, 0.52618 en el leaderboard público).

| | |
|---|---|
| **Video pitch** | [link al video] |
| **Integrantes** | [Nombre 1], [Nombre 2], [Nombre 3], [Nombre 4] |
| **Reporte del producto** | [REPORTE_PRODUCTO.md](REPORTE_PRODUCTO.md) |
| **Pesos del modelo** (2.95 GB) | [link de descarga] (ver el paso 2) |
| **Cómo se construyó el modelo** | [docs/guia_completa_del_modelo.md](docs/guia_completa_del_modelo.md) y [training/](training/README.md) |

## Qué hace

```mermaid
flowchart LR
    OM[Open-Meteo<br/>GFS de hoy, 27 km] -->|gfs_forecast.py, caché 3 h| Model[model-api :8000<br/>modelo v10b]
    Model -->|mapas 3 km| DB[(Postgres)]
    Model --> Prod[probabilidad de helada,<br/>alertas, recomendaciones]
    Web[frontend :3000<br/>terreno 3D + chat] -->|/api| Model
    Web -->|/agent| Agent[agent-api :8001<br/>asistente con LLM]
    Agent -->|herramientas| Model
```

1. **GFS actual.** `model-api` descarga el GFS de la grilla de 17 × 13 con el [`gfs_forecast.py` oficial](backend/app_model/service/core/gfs_forecast.py). Lo renueva cada 3 h y lo guarda en el volumen `gfs-cache`. Si Open-Meteo no responde, usa la última descarga.
2. **Modelo.** Para el día elegido corre la ventana de 49 horas del GFS por el ensamble v10b (28 U-Nets + regresiones kernel + MOS) y produce 9 mapas de 70 × 35 píxeles de 3 km.
3. **Productos.** Sobre esos mapas calcula la probabilidad de helada calibrada, las alertas, las recomendaciones por actividad y la serie de cada sitio.
4. **Interfaz y asistente.** La web muestra el terreno en 3D y lo compara con el GFS de 27 km. El chat responde preguntas como "¿va a helar esta noche en Recuay?".

## Cómo ejecutarlo en local

Requisitos: [Docker Desktop](https://www.docker.com/products/docker-desktop/) abierto, unos 8 GB libres en disco y conexión a internet (para Open-Meteo).

**1. Clonar**

```bash
git clone <url de este repositorio> && cd grupoz-hackathon-ai-pucp-2026
```

**2. Poner los pesos del modelo.** Pesan 2.95 GB y no caben en GitHub. Descárgalos de [link de descarga] y descomprímelos para que queden así:

```text
backend/app_model/artifacts/
├── manifest.json, static.npz, frost_sigma.json   ← ya vienen en el repositorio
├── unets/      ← 28 U-Nets (2.2 GB)
└── linear/     ← regresiones kernel, MOS y mapa de 00 UTC (0.75 GB)
```

**3. Configurar y levantar**

```bash
cp .env.example .env
```

Hay dos formas de levantarlo:

- **Sin cuentas externas (recomendado para probarlo):** usa una base de datos Postgres local. Solo el chat necesita una clave de LLM: pon `GOOGLE_API_KEY` en `.env` si quieres usarlo. Los mapas, las alertas y las recomendaciones funcionan sin clave.

  ```bash
  docker compose -f docker/docker-compose.yaml -f docker/docker-compose.local-db.yaml up --build -d
  ```

- **Con Supabase (como lo usa el equipo):** completa `DATABASE_HOST`, `DATABASE_USER` y `DATABASE_PASSWORD` en `.env`, con el *session pooler*, puerto 5432 (Supabase → Connect → Session pooler), y además `GOOGLE_API_KEY`.

  ```bash
  docker compose -f docker/docker-compose.yaml up --build -d
  ```

El primer `build` tarda varios minutos (instala PyTorch y copia los pesos). Cuando `docker compose -f docker/docker-compose.yaml ps` muestre los servicios como `healthy`:

**4. Usarlo:** abre **http://localhost:3000**, elige **Fecha → "Esta noche · GFS de hoy"** y pulsa **Predecir**. Haz clic en tu parcela en el mapa 3D o pregúntale al asistente: "¿Va a helar esta noche en Recuay? ¿Hasta qué hora protejo?".

### Probar la API sin la web

```bash
curl -s localhost:8000/health
curl -s localhost:8000/v1/gfs/latest | head -c 400; echo     # el GFS de hoy que bajó de Open-Meteo y los días disponibles
curl -s -X POST localhost:8000/v1/forecasts/live -H 'content-type: application/json' -d '{}' \
  | python3 -c "import sys,json; d=json.load(sys.stdin); print(d['forecast_id'], d['input'])"   # esta noche
# Con ese forecast_id: recomendación de protección contra heladas en Pastoruri (4883 m) y en Huaraz
curl -s "localhost:8000/v1/forecasts/<forecast_id>/recommendations?activity=frost_protection&lat=-9.92&lon=-77.18"
curl -s "localhost:8000/v1/forecasts/<forecast_id>/recommendations?activity=frost_protection&lat=-9.527&lon=-77.528"
```

La documentación interactiva está en http://localhost:8000/docs (modelo) y http://localhost:8001/docs (asistente). Los detalles de cada servicio están en [backend/app_model](backend/app_model/README.md), [backend/app_agent](backend/app_agent/README.md) y [frontend](frontend/README.md).

### Comandos útiles

```bash
alias dc='docker compose -f docker/docker-compose.yaml'   # agrega -f docker/docker-compose.local-db.yaml si usas la base local
dc ps                                # estado de los servicios
dc logs -f model-api                 # logs de un servicio (aquí se ve cada descarga del GFS)
dc restart agent-api                 # reiniciar un servicio (p. ej. tras cambiar .env)
dc up --build -d frontend            # reconstruir solo un servicio
dc down                              # detener y borrar los contenedores (la caché del GFS y la base local quedan en sus volúmenes)
```

## El modelo y la submission de Kaggle

- **Modelo:** v10b. Es un 65 % el promedio de 28 U-Nets residuales y un 35 % una parte lineal (3 regresiones kernel, 6 MOS locales y un MOS de vista diaria), con un mapa propio para las 00 UTC. Sacó **0.52618** en el leaderboard público. Entrenado solo con la data oficial y validado con cortes temporales hacia adelante.
- **El producto usa los mismos pesos:** `backend/app_model/artifacts/` es el paquete de la submission v10b. La API se comparó con los mapas de la submission en todo el test: la diferencia máxima de T es 0.0019 K ([backend/app_model/README.md](backend/app_model/README.md)).
- **Reproducir la submission:** [training/submission_notebook.ipynb](training/submission_notebook.ipynb). Hace dos cosas:
  - regenera `submission.csv` desde los pesos publicados en unos 5 minutos en CPU;
  - documenta y lanza el entrenamiento completo desde cero (28 U-Nets en GPU con Modal, modelos lineales y armado de la mezcla).

  El código de entrenamiento está en [training/](training/README.md).

## Estructura

| Carpeta | Qué hay |
|---|---|
| [backend/app_model](backend/app_model/README.md) | API del modelo (FastAPI): GFS de Open-Meteo, el ensamble v10b, la probabilidad de helada, alertas y recomendaciones |
| [backend/app_agent](backend/app_agent/README.md) | Asistente conversacional (LangChain/deepagents + Gemini) que usa la API del modelo como herramientas |
| [frontend](frontend/README.md) | Web (React + Three.js) servida por nginx: terreno 3D, comparación con el GFS, "¿Y si…?" y chat |
| [docker](docker/docker-compose.yaml) | `docker-compose.yaml` (stack completo) y `docker-compose.local-db.yaml` (Postgres local opcional) |
| [training](training/README.md) | Entrenamiento del modelo: `jadnet/`, `modal_app/`, `configs/`, `analysis/`, el notebook de la submission y los tests |
| [docs](docs/) | La guía completa del modelo, los análisis y el material de la presentación ([docs/presentation](docs/presentation/README.md)) |

Ninguna clave va en el código: todas se leen de `.env`, que no se versiona (plantilla en [.env.example](.env.example)).
