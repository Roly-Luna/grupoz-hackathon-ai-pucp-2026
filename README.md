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
    Model -->|mapas 3 km| DB[(db :5432<br/>Postgres en Docker)]
    Model --> Prod[probabilidad de helada,<br/>alertas, recomendaciones]
    Web[frontend :3000<br/>terreno 3D + chat] -->|/api| Model
    Web -->|/agent| Agent[agent-api :8001<br/>asistente con LLM]
    Agent -->|herramientas| Model
    Agent -->|memoria y conversaciones| DB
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

**3. Configurar y levantar.** Un solo comando levanta los 4 contenedores: la base de datos `db` (Postgres 17), `model-api`, `agent-api` y `frontend`. No hace falta ninguna cuenta externa de base de datos.

```bash
cp .env.example .env          # pon tu GOOGLE_API_KEY si quieres usar el chat
./start.sh
```

[start.sh](start.sh) corre `docker compose -f docker/docker-compose.yaml up --build -d --wait`, espera a que los 4 contenedores estén `healthy` y al final imprime los enlaces:

```text
  Andes 3 km está listo (db, model-api, agent-api y frontend: healthy)

  Web (frontend) .............. http://localhost:3000
  Swagger API del modelo ...... http://localhost:8000/docs
  Swagger API del asistente ... http://localhost:8001/docs
```

En la mayoría de terminales (VS Code, iTerm, Terminal) puedes abrir cada enlace con Cmd + clic. Si prefieres el comando de Docker directo, `docker compose -f docker/docker-compose.yaml up --build -d --wait` levanta lo mismo, pero sin imprimir los enlaces: Compose no permite mostrar texto propio al terminar.

Solo el chat necesita una clave de LLM (`GOOGLE_API_KEY` en `.env`). Los mapas, las alertas y las recomendaciones funcionan sin ella.

| Contenedor | Imagen | Puerto en tu máquina | Qué hace |
|---|---|---|---|
| `db` | `postgres:17-alpine` | ninguno (`db:5432` solo dentro de la red de Docker) | Guarda los pronósticos y las conversaciones en el volumen `pg-data` |
| `model-api` | [backend/app_model/Dockerfile](backend/app_model/Dockerfile) | `8000` | Modelo v10b, productos y GFS de hoy |
| `agent-api` | [backend/app_agent/Dockerfile](backend/app_agent/Dockerfile) | `8001` | Asistente conversacional |
| `frontend` | [frontend/Dockerfile](frontend/Dockerfile) | `3000` | Web; nginx reenvía `/api` a `model-api` y `/agent` a `agent-api` |

El orden de arranque lo controla Compose: primero `db` (espera a que `pg_isready` responda), después `model-api`, y al final `agent-api` y `frontend`. El primer `build` tarda varios minutos porque instala PyTorch y copia los pesos. Cuando aparezcan los enlaces (o `docker compose -f docker/docker-compose.yaml ps` muestre los 4 servicios como `healthy`), sigue con el paso 4.

**Base de datos.** Las dos APIs se conectan al contenedor `db` con las variables `DATABASE_*` que fija el compose. Las del `.env` de la raíz se ignoran. Las tablas se crean solas:

| Tabla | Servicio | Contenido |
|---|---|---|
| `forecasts` | model-api | Un pronóstico: modelo, ventana del GFS, horas predichas, latencia y modo (`full`/`fast`) |
| `forecast_maps` | model-api | Los 4 mapas de 70 × 35 (rh, t, u, v) de cada hora predicha. Se borran en cascada con su pronóstico |
| `agent_threads`, `agent_messages` | agent-api | El historial de conversaciones del chat |
| `checkpoints`, `checkpoint_blobs`, `checkpoint_writes`, `checkpoint_migrations` | agent-api | La memoria del agente (LangGraph `PostgresSaver`) |

Cuando el volumen `pg-data` está vacío, `db` corre [backend/app_model/sql/schema.sql](backend/app_model/sql/schema.sql) y [backend/app_agent/sql/schema.sql](backend/app_agent/sql/schema.sql). Además, cada servicio los vuelve a aplicar al arrancar; son idempotentes. La base usa el puerto estándar 5432 solo dentro de la red de Docker: no se publica en tu máquina, así que no choca con un Postgres que tengas instalado. Para ver las tablas y los datos desde la terminal, mira [Ver la base de datos desde la terminal](#ver-la-base-de-datos-desde-la-terminal).

Puedes cambiar las credenciales con las variables `POSTGRES_DB`, `POSTGRES_USER` y `POSTGRES_PASSWORD`. Defínelas en la shell o en `docker/.env`, no en el `.env` de la raíz. Si cambias las credenciales después del primer arranque, tienes que recrear el volumen (`down -v`).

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
alias dc='docker compose -f docker/docker-compose.yaml'
dc ps                                # estado de los 4 servicios (db, model-api, agent-api, frontend)
dc logs -f model-api                 # logs de un servicio (aquí se ve cada descarga del GFS)
dc restart agent-api                 # reiniciar un servicio (p. ej. tras cambiar .env)
dc up --build -d frontend            # reconstruir solo un servicio
dc exec db psql -U andes -d andes    # consola SQL de la base
dc down                              # detener y borrar los contenedores (la caché del GFS y la base quedan en sus volúmenes)
dc down -v                           # además borra los volúmenes: base de datos vacía y caché del GFS limpia
```

### Ver la base de datos desde la terminal

Todos los comandos se corren desde la raíz del repositorio con los contenedores levantados. Usan el `psql` que trae el contenedor `db`, así que no necesitas instalar Postgres en tu máquina.

**Consola SQL interactiva:**

```bash
docker compose -f docker/docker-compose.yaml exec db psql -U andes -d andes
```

Dentro de la consola:

| Comando | Qué hace |
|---|---|
| `\dt` | Lista las tablas |
| `\d forecasts` | Muestra las columnas, índices y restricciones de una tabla |
| `\x auto` | Muestra en vertical las filas que no caben a lo ancho |
| `select ... ;` | Corre una consulta (termina siempre en `;`) |
| `q` | Cierra el paginador cuando un resultado es largo |
| `\q` | Sale de la consola |

**Consultas directas, sin entrar a la consola** (cada una imprime el resultado y termina):

```bash
alias dbsql='docker compose -f docker/docker-compose.yaml exec db psql -U andes -d andes'

# Tablas y su estructura
dbsql -c '\dt'
dbsql -c '\d forecasts'

# Cuántas filas tiene cada tabla
dbsql -c "select 'forecasts' as tabla, count(*) from forecasts
          union all select 'forecast_maps', count(*) from forecast_maps
          union all select 'agent_threads', count(*) from agent_threads
          union all select 'agent_messages', count(*) from agent_messages
          union all select 'checkpoints', count(*) from checkpoints;"

# Pronósticos guardados, del más reciente al más antiguo
dbsql -c "select id, created_at, mode, input_start, input_hours, cardinality(target_times) as horas, latency_ms
          from forecasts order by created_at desc limit 10;"

# Mapas por hora de un pronóstico. Cada mapa tiene 2450 valores, así que solo se muestra el primer píxel de T en °C
dbsql -c "select forecast_id, valid_time, round(t[1]::numeric - 273.15, 2) as t_c_pixel0, cardinality(t) as pixeles
          from forecast_maps order by forecast_id, valid_time limit 20;"

# Conversaciones del chat
dbsql -c "select thread_id, created_at, updated_at from agent_threads order by updated_at desc limit 10;"

# Mensajes del chat (pregunta, respuesta recortada, cuántas herramientas usó el agente y cuánto tardó)
dbsql -c "select id, thread_id, created_at, left(user_message, 60) as pregunta, left(ai_message, 80) as respuesta,
                 jsonb_array_length(tool_calls) as tools, latency_ms
          from agent_messages order by created_at desc limit 10;"

# Herramientas que llamó el agente en el último mensaje
dbsql -At -c "select jsonb_pretty(tool_calls) from agent_messages order by created_at desc limit 1;"

# Memoria del agente (checkpoints de LangGraph) por conversación
dbsql -c "select thread_id, count(*) as checkpoints from checkpoints group by thread_id;"
```

**Exportar o borrar datos:**

```bash
# Copia de seguridad de toda la base en un archivo de tu máquina
docker compose -f docker/docker-compose.yaml exec -T db pg_dump -U andes -d andes > backup_andes.sql

# Vaciar la base: borra los contenedores y los volúmenes. La base se vuelve a crear vacía con el siguiente `up`
docker compose -f docker/docker-compose.yaml down -v
```

`dbsql` sirve solo en la terminal donde definiste el alias. Para que dure, agrega la línea `alias` a tu `~/.zshrc`.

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
| [docker](docker/docker-compose.yaml) | `docker-compose.yaml`: el stack completo en 4 contenedores (`db` Postgres, `model-api`, `agent-api`, `frontend`) |
| [training](training/README.md) | Entrenamiento del modelo: `jadnet/`, `modal_app/`, `configs/`, `analysis/`, el notebook de la submission y los tests |
| [docs](docs/) | La guía completa del modelo, los análisis y el material de la presentación ([docs/presentation](docs/presentation/README.md)) |

Ninguna clave va en el código: todas se leen de `.env`, que no se versiona (plantilla en [.env.example](.env.example)).
