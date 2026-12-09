# Andes 3 km: la helada de esta noche, en tu parcela

**Andes 3 km** toma el pronóstico global gratuito GFS (27 km), lo pasa por nuestro modelo de IA y devuelve en segundos el mapa de 3 km de la Cordillera Blanca y el Callejón de Huaylas: temperatura, humedad y viento. Con ese mapa responde la pregunta de cada tarde en la puna: **¿va a helar esta noche en mi parcela y hasta qué hora puedo protegerla?**

- **Para quién:** agricultores y cooperativas de la puna (3500–4500 m), municipalidades, guías de montaña y operadores de drones.
- **Qué entrega:** la probabilidad de helada hora por hora en cada cuadrado de 3 km, la hora límite para actuar, alertas por zona y altura, recomendaciones por actividad y un asistente que responde en español.
- **Modelo:** v10b, el mismo de nuestra submission de Kaggle (0.52618 en el leaderboard público). Combina 28 U-Nets (65 %) con regresiones kernel y MOS (35 %).

| | |
|---|---|
| **Video pitch** | [link al video pitch](https://youtu.be/Z4oSjtlVogM) |
| **Equipo** | GrupoZ |
| **Integrantes** | Roly Luna, Cayo Negrón, Andre Quispe |
| **Reporte del producto** | [REPORTE_PRODUCTO.md](REPORTE_PRODUCTO.md) |
| **Pesos del modelo** (2.64 GB) | [Google Drive](https://drive.google.com/drive/folders/15YkvKdr6meJ1w8Whkpu61u17bYBa0nB9?usp=sharing) |

```mermaid
flowchart LR
    user(["Usuario en el navegador"])
    gfs["Open-Meteo<br/>GFS de hoy, 27 km"]

    subgraph stack["Docker Compose: 4 contenedores"]
        web["frontend :3000<br/>mapa 3D y chat"]
        agent["agent-api :8001<br/>asistente con LLM"]
        model["model-api :8000<br/>modelo v10b, 3 km"]
        db[("db: Postgres 17<br/>pronósticos y chats")]
    end

    user --> web
    web -- "/api" --> model
    web -- "/agent" --> agent
    agent -- "herramientas" --> model
    gfs --> model
    model --> db
    agent --> db
```

## 1. Levantar el producto (Docker)

**Requisitos:** [Docker Desktop](https://www.docker.com/products/docker-desktop/) abierto, unos 8 GB libres en disco e internet.

1. **Pesos del modelo.** Descárgalos de [link de pesos del modelo](https://drive.google.com/drive/folders/15YkvKdr6meJ1w8Whkpu61u17bYBa0nB9?usp=sharing) y descomprímelos en `backend/app_model/artifacts/`, de modo que queden las carpetas `unets/` y `linear/` junto a los archivos que ya trae el repositorio.

```bash
backend/
└── app_model/
      └── artifacts/
         ├── linear/        <-- Pesos descomprimidos!
         ├── unets/         <-- Pesos descomprimidos!
         ├── frost_sigma.json
         ├── manifest.json 
         └── static.npz
```
2. **Configuración.** Copia la plantilla y pon tu `GOOGLE_API_KEY`. Solo la necesita el chat; los mapas, las alertas y las recomendaciones funcionan sin ella.

   ```bash
   cp .env.example .env
   ```

3. **Levantar todo con un comando:**

   ```bash
   ./start.sh
   ```

   Construye y levanta los 4 contenedores y espera a que estén `healthy`. Al terminar imprime los enlaces:

   | Qué | URL |
   |---|---|
   | Web (frontend) | http://localhost:3000 |
   | Swagger de la API del modelo | http://localhost:8000/docs |
   | Swagger de la API del asistente | http://localhost:8001/docs |

   El primer build tarda varios minutos (instala PyTorch y copia los pesos). [start.sh](start.sh) solo ejecuta `docker compose -f docker/docker-compose.yaml up --build -d --wait` y luego imprime los enlaces.

4. **Usarlo:** en la web elige **Fecha → "Esta noche · GFS de hoy"**, pulsa **Predecir** y haz clic en tu parcela, o pregúntale al asistente: "¿Va a helar esta noche en Recuay?".

| Contenedor | Qué hace |
|---|---|
| `db` | Postgres 17. Guarda los pronósticos y las conversaciones en el volumen `pg-data`. Solo es accesible dentro de Docker. |
| `model-api` | Descarga el GFS de hoy, corre el modelo y calcula heladas, alertas y recomendaciones. |
| `agent-api` | Asistente conversacional (Gemini) que usa la API del modelo como herramientas. |
| `frontend` | Web en nginx. Reenvía `/api` a `model-api` y `/agent` a `agent-api`. |

### Comandos útiles

```bash
alias dc='docker compose -f docker/docker-compose.yaml'
dc ps                       # estado de los contenedores
dc logs -f model-api        # logs de un servicio
dc restart agent-api        # reiniciar un servicio
dc down                     # detener (los datos quedan en los volúmenes)
dc down -v                  # detener y borrar los datos (base vacía en el siguiente arranque)
```

## 2. Ver la base de datos

Las tablas se crean solas al levantar Docker:

| Tabla | Contenido |
|---|---|
| `forecasts` | Un pronóstico: modelo, ventana del GFS, horas predichas, latencia y modo |
| `forecast_maps` | Los mapas de 70 × 35 (rh, t, u, v) de cada hora de un pronóstico |
| `agent_threads`, `agent_messages` | Conversaciones del chat |
| `checkpoints`, `checkpoint_*` | Memoria del agente (LangGraph) |

**Consola SQL**, sin instalar nada en tu máquina:

```bash
docker compose -f docker/docker-compose.yaml exec db psql -U andes -d andes
```

Dentro de la consola: `\dt` lista las tablas, `\d forecasts` muestra las columnas de una tabla, `select ... ;` corre una consulta y `\q` sale.

**Consultas directas:**

```bash
alias dbsql='docker compose -f docker/docker-compose.yaml exec db psql -U andes -d andes'
dbsql -c '\dt'
dbsql -c "select id, created_at, mode, cardinality(target_times) as horas from forecasts order by created_at desc limit 10;"
dbsql -c "select thread_id, created_at, left(user_message, 60) as pregunta, left(ai_message, 80) as respuesta
          from agent_messages order by created_at desc limit 10;"
```

`forecast_maps` guarda arreglos de 2450 valores por columna, así que evita `select *` en esa tabla. Para sacar una copia de seguridad: `docker compose -f docker/docker-compose.yaml exec -T db pg_dump -U andes -d andes > backup.sql`.

## 3. Entrenar el modelo (notebooks)

> Esta parte es **solo para quien quiera reentrenar el modelo** con los notebooks. No hace falta para usar la web ni las APIs: el producto de Docker ya trae los pesos.

Los notebooks están en [training/notebooks/](training/notebooks/) y corren en **Google Colab**. Ábrelos con *Archivo → Abrir cuaderno → GitHub*. Necesitas Google Drive con unos 15 GB libres.

**Ejecútalos en este orden:**

| # | Notebook | Qué hace | Entorno |
|---|---|---|---|
| 1 | `eda.ipynb` | Monta tu Drive, crea la carpeta de trabajo `andes3km` y revisa los datos | CPU |
| 2 | `processing.ipynb` | Prepara los datos y los guarda en `andes3km/processed/` | CPU |
| 3 | `model.ipynb` | Entrena los 28 U-Nets y los modelos lineales, los combina y genera `andes3km/bundle/` | **GPU T4** (*Entorno de ejecución → Cambiar tipo → T4 GPU*) |

**Antes de entrenar, pon los datos en tu Drive:**

1. Ejecuta las primeras celdas de `eda.ipynb`. Al montar tu Drive se crea la carpeta **`MyDrive/andes3km`**.
2. Dentro de esa carpeta crea una carpeta llamada **`data`** y sube ahí los 4 archivos de la competencia:

   ```text
   MyDrive/andes3km/data/
   ├── train.npz
   ├── test.npz
   ├── static.npz
   └── sample_submission.csv
   ```

3. Vuelve a ejecutar `eda.ipynb` completo y sigue con `processing.ipynb` y `model.ipynb`.

Todo lo que generan los notebooks queda en `MyDrive/andes3km`. Si Colab se desconecta, vuelve a ejecutar el notebook: los pasos terminados se saltan. Al final, para que la API use tu modelo, copia `andes3km/bundle/` en `backend/app_model/artifacts/`. Más detalles en [training/README.md](training/README.md).

## Estructura

| Carpeta | Qué hay |
|---|---|
| [backend/app_model](backend/app_model/README.md) | API del modelo (FastAPI): GFS de Open-Meteo, el modelo v10b, heladas, alertas y recomendaciones |
| [backend/app_agent](backend/app_agent/README.md) | Asistente conversacional (deepagents + Gemini) |
| [frontend](frontend/README.md) | Web (React + Three.js) servida por nginx |
| [docker](docker/docker-compose.yaml) | `docker-compose.yaml` con los 4 contenedores |
| [training](training/README.md) | Notebooks y código de entrenamiento |

Ninguna clave va en el código: todas se leen de `.env`, que no se versiona (plantilla en [.env.example](.env.example)).
