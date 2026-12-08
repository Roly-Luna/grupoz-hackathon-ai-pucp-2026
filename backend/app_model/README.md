# backend/app_model: API del modelo de downscaling v10b

Este servicio recibe el pronóstico GFS crudo de la Cordillera Blanca (o lo descarga él mismo de Open-Meteo: [GFS de hoy](#313-get-v1gfslatest)) y, en unos segundos, devuelve mapas de 3 km tipo WRF hechos con nuestro mejor modelo de Kaggle. Los guarda y los entrega como JSON, imágenes PNG, series por punto, alertas, probabilidad de helada y recomendaciones por actividad. Si se necesita la respuesta antes, el `POST` acepta `"mode": "fast"`, que corre 8 de las 28 U-Nets ([modo rápido](#modo-rápido-mode-fast)).

## Índice
- [¿Por qué la API usa `artifacts/static.npz` si no usa datos?](#por-qué-la-api-usa-artifactsstaticnpz-si-no-usa-datos)
- [Arquitectura de la API](#arquitectura-de-la-api): diagrama, tabla de todos los endpoints y cómo va una predicción
1. [Qué es y qué modelo lleva adentro](#1-qué-es-y-qué-modelo-lleva-adentro)
2. [Cómo se usa en 3 pasos](#2-cómo-se-usa-en-3-pasos)
   - [Cómo funciona la ventana de tiempo: start_time, frames y target_times](#cómo-funciona-la-ventana-de-tiempo-start_time-frames-y-target_times) (léelo si recibes `422` por `target_times`)
3. [Las APIs, una por una](#3-las-apis-una-por-una)
4. [Cómo se calculan las alertas, la probabilidad de helada y las recomendaciones](#4-cómo-se-calculan-las-alertas-la-probabilidad-de-helada-y-las-recomendaciones)
5. [Guía para el frontend](#5-guía-para-el-frontend)
6. [Base de datos: qué se guarda y cuándo](#6-base-de-datos)
7. [Pesos, ejecución y recursos](#7-pesos-ejecución-y-recursos)
8. [Pruebas](#8-pruebas)
9. [El agente usa esta API](#9-el-agente-usa-esta-api)
10. [Estructura del código](#10-estructura-del-código)

## ¿Por qué la API usa `artifacts/static.npz` si no usa datos?

Porque `static.npz` **no son datos**: ni datos del tiempo ni datos de entrenamiento. Es un archivo de 10 KB (10216 bytes) con la **geometría fija del dominio**, la misma para todos los pedidos:

| Clave | Forma | Qué es |
|---|---|---|
| `dem` | 70×35 | Altura del terreno de cada píxel WRF, en metros (de 115.3 a 5781.8 m) |
| `wrf_lats`, `wrf_lons` | 70 y 35 | Latitud de cada fila y longitud de cada columna de la malla WRF |
| `gfs_lats`, `gfs_lons` | 17 y 13 | Latitud de cada fila y longitud de cada columna de la malla GFS |
| `vars` | 4 | Nombres de las variables: `RH`, `T`, `U`, `V` |

Para qué la usa el modelo (cada punto se comprobó en el código):
- **Las U-Nets ven la montaña con ella.** Cada U-Net recibe como canales de entrada el DEM estandarizado y la latitud y la longitud de cada píxel (`static_channels` en [core/unets.py](service/core/unets.py)).
- **Sin coordenadas no hay interpolación.** El paso bilineal de 17×13 a 70×35 (`regrid_bilinear` en [core/grid.py](service/core/grid.py)) y las plantillas de celdas GFS vecinas de los MOS y del mapa mix8 de 00 UTC (`stencil_groups` y `stencil_cells` en [core/features.py](service/core/features.py)) se calculan con las coordenadas de las dos mallas.
- **Los productos usan la altura y el píxel más cercano.** `point` y `recommendations` buscan el píxel más cercano al sitio con `wrf_lats` y `wrf_lons` y devuelven su altura; `alerts` usa la altura para `max_elevation_m` y para describir el peor píxel ([core/products.py](service/core/products.py)); los PNG dibujan las curvas de nivel con el DEM.
- **Sin este archivo el modelo no corre**, igual que sin sus pesos: `V10bForecaster.load` lo lee primero y se lo pasa a cada componente ([core/blend.py](service/core/blend.py)).

La API **nunca lee `train.npz` ni `test.npz`**. Cada pedido usa solo el GFS que envía el cliente; lo demás son los pesos y coeficientes ya exportados en `artifacts/`.

---

## Arquitectura de la API

Un solo proceso `uvicorn` ([Dockerfile](Dockerfile), sin `--workers`) sirve la app de FastAPI. Al arrancar, `runtime_lifespan` ([main.py:62](service/main.py#L62)) hace tres cosas una sola vez: fija los hilos de PyTorch, carga el modelo completo en memoria (`V10bForecaster.load`, [core/blend.py:184](service/core/blend.py#L184)) y abre el pool de conexiones a Postgres ([main.py:39](service/main.py#L39)). Después, cada request pasa por estas capas:

```mermaid
flowchart TB
    CL["Clientes<br/>frontend: nginx pasa /api/* y /v1/* a model-api:8000<br/>agent-api: sus herramientas solo hacen GET<br/>curl y Swagger en /docs"]

    subgraph APP["FastAPI app · service/main.py · un proceso uvicorn"]
        LS["runtime_lifespan, una vez al arrancar<br/>torch.set_num_threads con TORCH_THREADS<br/>V10bForecaster.load: static.npz, manifest.json,<br/>28 U-Nets, ridges, MOS, mix8 y frost_sigma.json<br/>ConnectionPool y ensure_schema, si hay DATABASE_HOST, USER y PASSWORD"]
        MW["CORSMiddleware, solo si CORS_ORIGINS no está vacío<br/>GET, POST, DELETE · expone Location y ETag"]
        RT["router · service/api.py<br/>primero dependencies.py: 503 sin modelo o sin base<br/>después pydantic valida: 422"]
    end

    CL --> MW --> RT

    subgraph EP["Endpoints"]
        subgraph SYS["Estado y catálogo · no leen tablas"]
            E1["GET /health<br/>¿modelo cargado? ping select 1"]
            E2["GET /v1/model<br/>ficha del modelo y entrada esperada"]
            E3["GET /v1/activities<br/>catálogo de las 6 actividades"]
        end
        subgraph FC["forecasts"]
            E4["POST /v1/forecasts<br/>corre el modelo y guarda"]
            E5["GET /v1/forecasts/{id}<br/>pronóstico guardado: malla o cells"]
            E6["DELETE /v1/forecasts/{id}<br/>borra pronóstico y mapas"]
        end
        subgraph PJ["Productos JSON · se calculan al leer"]
            E7["GET …/point<br/>serie del píxel más cercano"]
            E8["GET …/alerts<br/>helada, viento fuerte, aire seco"]
            E9["GET …/frost<br/>probabilidad de helada"]
            E10["GET …/recommendations<br/>horas para una actividad"]
        end
        subgraph PP["Mapas PNG · se dibujan al leer"]
            E11["GET …/maps/{variable}.png<br/>mapa rh, t o wind"]
            E12["GET …/frost.png<br/>mapa de probabilidad de helada"]
        end
    end

    RT --> EP
    EP --> H["handlers.py<br/>una función por endpoint"]

    subgraph CORE["service/core"]
        BL["V10bForecaster.predict · blend.py<br/>03–21 UTC: 0.65 unet + 0.35 lin<br/>00 UTC: solo el mapa mix8"]
        UN["unets.py<br/>16 U-Nets estándar + 12 IC<br/>modo fast: 4 + 4"]
        LIN["kernel_ridge.py · mos.py · day_mos.py<br/>3 kernel ridges, 6 MOS locales, MOS diario"]
        U00["utc00_map.py<br/>mapa de 00 UTC mix8"]
        PRD["products.py<br/>site_conditions · hour_alerts<br/>frost_probability · hour_frost"]
        REC["recommendations.py<br/>recommend: reglas, puntaje, ventanas"]
        REN["render.py<br/>render_map · render_probability_map"]
        BL --> UN
        BL --> LIN
        BL --> U00
    end

    H -- "solo el POST" --> BL
    H -- "save, get, delete, ping" --> RP["repository.py<br/>PostgresForecastRepository"]
    RP --> DB[("Postgres (contenedor db)<br/>public.forecasts<br/>public.forecast_maps")]
    H -- "GET de un id, después de leer la base" --> CA{"cached_response<br/>¿If-None-Match coincide con el ETag?"}
    CA -- "sí" --> R304["304 sin body<br/>no calcula ni dibuja nada"]
    CA -- "no" --> B["arma el body:<br/>forecast_response, point, alerts,<br/>frost, recommendations o PNG"]
    B --> PRD
    B --> REC
    B --> REN
    B --> R200["200 con ETag y<br/>Cache-Control: public, max-age=31536000, immutable"]
```

- **El modelo solo corre en el `POST`.** Todos los `GET` de un pronóstico leen los mapas guardados y calculan su producto en ese momento (sección [4](#4-cómo-se-calculan-las-alertas-la-probabilidad-de-helada-y-las-recomendaciones)).
- **La caché no ahorra la lectura de la base.** Cada `GET` de un id llama primero a `load` ([handlers.py:620](service/handlers.py#L620)) y después a `cached_response` ([handlers.py:284](service/handlers.py#L284)). Con un `If-None-Match` que coincide, la respuesta es `304` y no se arma el body (no se dibuja el PNG ni se calculan las alertas), pero la base sí se leyó. Por eso un id borrado responde `404` aunque el cliente tenga su `ETag`.
- **El `ETag`** es `"` + los primeros 32 caracteres hexadecimales de `sha256("{API_VERSION}|{id}|{URL completa}")` + `"` ([handlers.py:251](service/handlers.py#L251)), con `API_VERSION = "2.1.0"` ([service/\_\_init\_\_.py](service/__init__.py)). Cambia con el host, la query o la versión de la API.

### Todos los endpoints

Comprobado contra cada `@router` de [service/api.py](service/api.py). "Lee" quiere decir que llama a `repository.get` (dos `SELECT`, sección [6](#6-base-de-datos)).

| Método | Ruta | Qué hace | Parámetros principales | Base de datos | Respuesta |
|---|---|---|---|---|---|
| `GET` | [`/health`](#31-get-health) ([api.py:67](service/api.py#L67)) | Dice si el modelo está cargado y si la base responde | — | Solo `select 1` (espera una conexión del pool 5 s como máximo), no lee tablas | JSON `HealthResponse` |
| `GET` | [`/v1/model`](#32-get-v1model) ([api.py:82](service/api.py#L82)) | Ficha del modelo: miembros, pesos, modos y la entrada GFS esperada | — | No | JSON `ModelCardResponse` |
| `GET` | [`/v1/activities`](#33-get-v1activities) ([api.py:347](service/api.py#L347)) | Las 6 actividades con sus reglas | — | No | JSON `ActivitiesResponse` |
| `POST` | [`/v1/forecasts`](#34-post-v1forecasts) ([api.py:98](service/api.py#L98)) | Corre el modelo, guarda el pronóstico y lo devuelve con `links` | body: `gfs.start_time`, `gfs.frames` (1 a 96), `target_times` (hasta 32), `cells`, `client_reference` (hasta 128 caracteres), `mode` (`full` o `fast`) | **Escribe** 1 fila en `forecasts` y 1 fila por hora en `forecast_maps`, en una transacción | `201` JSON `ForecastResponse`, cabeceras `Location` y `Cache-Control: no-store` |
| `GET` | [`/v1/gfs/latest`](#313-get-v1gfslatest) ([api.py:121](service/api.py#L121)) | El GFS actual de la grilla 17 × 13, descargado de Open-Meteo y guardado en caché, con los días que tienen la ventana completa | — | No | JSON `LiveGfsResponse` (cubo en base64), `Cache-Control: no-cache` |
| `POST` | [`/v1/forecasts/live`](#314-post-v1forecastslive) ([api.py:141](service/api.py#L141)) | Igual que `POST /v1/forecasts`, pero toma del GFS actual la ventana de 49 horas de `day`. Con `{}`, la noche que empieza hoy en Lima | body: `day`, `target_times`, `cells`, `client_reference`, `mode` | **Escribe**, igual que el `POST` | `201` JSON `ForecastResponse`; con descarga vieja, cabecera `X-GFS-Warning` |
| `GET` | [`/v1/forecasts/{id}`](#35-get-v1forecastsid) ([api.py:164](service/api.py#L164)) | El mismo body del `POST`, desde la base | `cells` (`fila:col,…`) | Lee | JSON `ForecastResponse`, cacheable |
| `DELETE` | [`/v1/forecasts/{id}`](#36-delete-v1forecastsid) ([api.py:186](service/api.py#L186)) | Borra el pronóstico y sus mapas | — | **Borra** la fila de `forecasts`; los mapas caen por `on delete cascade` | `204` sin body |
| `GET` | [`/v1/forecasts/{id}/maps/{variable}.png`](#37-get-v1forecastsidmapsvariablepng) ([api.py:204](service/api.py#L204)) | Dibuja una hora: `rh`, `t` (°C) o `wind` (velocidad y flechas) | `variable`, `valid_time` | Lee | `image/png`, cacheable |
| `GET` | [`/v1/forecasts/{id}/point`](#38-get-v1forecastsidpoint) ([api.py:226](service/api.py#L226)) | Serie del tiempo en el píxel más cercano a un sitio | `lat`, `lon` | Lee | JSON `PointResponse`, cacheable |
| `GET` | [`/v1/forecasts/{id}/alerts`](#39-get-v1forecastsidalerts) ([api.py:248](service/api.py#L248)) | Área con helada, viento fuerte y aire seco, y un nivel por hora | `frost_c`, `wind_ms`, `dry_rh`, `max_elevation_m` | Lee | JSON `AlertsResponse`, cacheable |
| `GET` | [`/v1/forecasts/{id}/frost`](#311-get-v1forecastsidfrost) ([api.py:270](service/api.py#L270)) | Probabilidad de helada por hora: dominio, celdas o un sitio | `threshold_c`, `cells`, `lat` y `lon` juntos | Lee | JSON `FrostResponse`, cacheable |
| `GET` | [`/v1/forecasts/{id}/frost.png`](#312-get-v1forecastsidfrostpng) ([api.py:297](service/api.py#L297)) | Mapa de la probabilidad de helada de una hora | `valid_time`, `threshold_c` | Lee | `image/png`, cacheable |
| `GET` | [`/v1/forecasts/{id}/recommendations`](#310-get-v1forecastsidrecommendations) ([api.py:320](service/api.py#L320)) | Califica cada hora para una actividad en un sitio y arma las mejores ventanas | `activity`, `lat`, `lon` | Lee | JSON `RecommendationsResponse`, cacheable |

"Cacheable" = `Cache-Control: public, max-age=31536000, immutable`, `ETag` y `304` con `If-None-Match`. FastAPI también sirve `/docs` y `/openapi.json`.

### Cómo va una predicción

Lo que pasa dentro de `POST /v1/forecasts`, en orden (`create_forecast`, [handlers.py:642](service/handlers.py#L642)):

1. **Validación.** Pydantic revisa el body contra `ForecastRequest` ([schemas.py:181](service/schemas.py#L181)): campos extra prohibidos, de 1 a 96 frames de 17×13 por variable, valores dentro de `INPUT_RANGES` (RH 0–105 %, T 180–340 K, U y V ±75 m/s), `start_time` en hora exacta. Si algo falla, responde `422` con una línea por error (`invalid_request`, [handlers.py:186](service/handlers.py#L186)). Si no hay modelo o no hay base configurada, `dependencies.py` responde `503`. FastAPI resuelve esas dependencias **antes** de validar el body: sin modelo o sin base, un body inválido recibe `503` y no `422`. Solo un JSON mal formado da `422` antes, porque se decodifica al leer el body.
2. **Serie GFS.** `build_series` ([handlers.py:411](service/handlers.py#L411)) arma un cubo `(n, 17, 13, 4)` en float32 con una hora por frame desde `start_time`.
3. **Horas objetivo.** `select_targets` ([handlers.py:493](service/handlers.py#L493)) valida `target_times` o, si no vienen, elige las horas 00–21 UTC de la ventana con contexto completo. Si no hay ninguna, `422`.
4. **Inferencia en CPU.** `forecaster.predict(series, targets, mode)` ([core/blend.py:226](service/core/blend.py#L226)), cronometrado con `time.perf_counter` para `latency_ms`. Las horas de 00 UTC salen solo del mapa mix8 (con la RH recortada a 0–100). Las demás salen de `predict_parts` ([core/blend.py:255](service/core/blend.py#L255)):

   $$\text{unet} = \sum_k w_k\,U_k \qquad \left(\textstyle\sum_{\text{estándar}} w_k = 0.6,\ \sum_{\text{IC}} w_k = 0.4\right)$$

   $$\text{mos} = \tfrac{2}{3}\,\overline{\text{MOS}}_{6} + \tfrac{1}{3}\,\text{MOS}_{\text{día}} \qquad \text{lin} = \tfrac{1}{3}\,\overline{\text{ridge}}_{3} + \tfrac{2}{3}\,\text{mos} \qquad \text{out} = 0.65\,\text{unet} + 0.35\,\text{lin}$$

   Después la RH se recorta a 0–100 y cada valor bajo 25 % sube la mitad de lo que le falta: $RH \leftarrow RH + 0.5\,(25 - RH)$ si $RH < 25$ (`clip_rh` y `lift_low_rh`, [core/blend.py:109](service/core/blend.py#L109)). Los pesos salen de `recipe` en [artifacts/manifest.json](artifacts/manifest.json). La salida tiene forma `(horas, 4, 70, 35)`: RH %, T K, U y V m/s, fila 0 = sur.
5. **Registro.** Se arma un `ForecastRecord` con un `uuid4` nuevo, `created_at` = ahora en UTC, los mapas, el modo y la ventana de entrada.
6. **Guardado.** `store` → `repository.save` ([repository.py:152](service/repository.py#L152)): una transacción con el `INSERT` en `forecasts` y los `INSERT` en `forecast_maps`. Si la base falla, `503` con `"The forecast was computed but could not be stored; the database is unavailable"`: el modelo ya corrió, pero no se devuelve nada.
7. **Respuesta.** `forecast_response` ([handlers.py:573](service/handlers.py#L573)) arma el body desde el registro en memoria (no vuelve a leer la base): avisos de contexto, resumen min/media/máx por variable, la malla o las `cells` pedidas y los `links`. Responde `201` con `Location: /v1/forecasts/{id}` y `Cache-Control: no-store`.

Todo pasa en ese orden dentro del mismo request: no hay tareas en segundo plano ni pasos en paralelo. El detalle de la base está en la [sección 6](#6-base-de-datos).

---

## 1. Qué es y qué modelo lleva adentro

**Qué es:** una API REST (FastAPI) que hace *downscaling* en tiempo real: convierte el GFS horario (malla de 17×13, 0.25°) en mapas de 70×35 píxeles (unos 3 km) de humedad relativa a 2 m, temperatura a 2 m y viento a 10 m.

**Qué modelo usa:** el ensamble **v10b**, el mismo de nuestra mejor submission de Kaggle, `final_blend_v10b_mix8_day_w13.csv`, con score público **0.52618**.

- **Lo que entra:** los campos GFS horarios crudos que envía el cliente (RH %, T K, U y V m/s).
- **Lo que corre:** 28 U-Nets, 3 kernel ridges, 6 MOS locales, el MOS de vista diaria y el mapa de 00 UTC (mix8). Al final los mezcla con la receta v10b.
- **Lo que guarda:** cada pronóstico va a Postgres (el contenedor `db` de Docker Compose).
- **Lo que no toca:** `data/`, `train.npz` ni `test.npz`. Todo lo que necesita está en `artifacts/`: los pesos, los coeficientes exportados y la malla estática.

```mermaid
flowchart LR
    GFS["GFS horario<br/>17×13 × (RH, T, U, V)"] --> PREP["Preparación<br/>bilineal a 70×35, horas vecinas,<br/>estadísticas diarias, campos derivados"]
    PREP --> U1["16 U-Nets estándar"]
    PREP --> U2["12 U-Nets IC<br/>(leen el GFS de 00 UTC)"]
    PREP --> KR["3 kernel ridges<br/>v3pt3h / q / e"]
    PREP --> M6["6 MOS locales<br/>m3a, m4all, m4e, m3d, m4dir, m4l5"]
    PREP --> DM["MOS de vista diaria"]
    PREP --> MX["Mapa 00 UTC (mix8)<br/>19 ridges por píxel"]
    U1 -->|0.6| UNET["unet"]
    U2 -->|0.4| UNET
    M6 -->|2/3| MOS["mos"]
    DM -->|1/3| MOS
    KR -->|1/3| LIN["lin"]
    MOS -->|2/3| LIN
    UNET -->|0.65| OUT["03–21 UTC<br/>clip RH 0–100 y<br/>RH &lt; 25 % sube a mitad de camino a 25 %"]
    LIN -->|0.35| OUT
    MX --> OUT0["00 UTC<br/>mix8, clip RH"]
```

### Peso de cada pieza en el mapa final

`GET /v1/model` devuelve esta tabla. Se calcula desde [artifacts/manifest.json](artifacts/manifest.json) y `unets/members.json`.

| Componente | Modelos | Horas UTC | Peso | Código |
|---|---|---|---|---|
| `unet_standard` | 16 JADNet (fm30d3, fm30d3s7, fm30d3s11, fm30d3s23, fm30d2, fm30d2tw, fm30, fpos32, fpix, fhw1, fm30d4, fm30d4s7, fgsk, fgsks7, fhw2, fmo3) | 03–21 | 0.39 | [core/unets.py](service/core/unets.py), [core/network/](service/core/network/) |
| `unet_ic` | 12 JADNet (fic, fics7, ficgsk, ficd4, ficctx, ficctxs7, ficctxgsk, ficctxgsks7, ficctxder, ficctxders7, ficw12, ficw12s7) | 03–21 | 0.26 | ídem |
| `kernel_ridge` | v3pt3h, v3pt3q, v3pt3e | 03–21 | 0.11667 | [core/kernel_ridge.py](service/core/kernel_ridge.py) |
| `local_mos` | m3a, m4all, m4e, m3d, m4dir, m4l5 | 03–21 | 0.15556 | [core/mos.py](service/core/mos.py) |
| `day_mos` | MOS de vista diaria (penalización ×0.125) | 03–21 | 0.07778 | [core/day_mos.py](service/core/day_mos.py) |
| `utc00_map` | mix8: 8 RH, 3 T, 4 U, 4 V | 00 | 1.0 | [core/utc00_map.py](service/core/utc00_map.py) |

- La receta completa está en [core/blend.py](service/core/blend.py) (`V10bForecaster`).
- Cada miembro recorta su RH a 0–100 antes de promediarse, como en la submission.
- **Modelos lineales:** se ajustaron con todas las filas de entrenamiento hasta el 30 de junio de 2024. Sus pesos de recencia y sus medias por hora quedaron congelados en el bundle.
- **U-Nets:** corren en CPU y en float32.

### Modo rápido (`mode: "fast"`)

El `POST /v1/forecasts` acepta un campo opcional `mode`:
- **`full` (por defecto):** las 28 U-Nets, exactamente la submission de Kaggle. Un request sin `mode` responde igual que antes de que existiera el campo.
- **`fast`:** las 4 primeras U-Nets estándar y las 4 primeras IC, en el orden de [artifacts/unets/members.json](artifacts/unets/members.json). Dentro de cada familia los pesos se reescalan para que las estándar sigan sumando 0.6 y las IC 0.4 del promedio de U-Nets. Todo lo demás de la receta v10b (modelos lineales, pesos 0.65 / 0.35, reglas de humedad y mapa de 00 UTC) no cambia.

| U-Net | Familia | Peso en el promedio de U-Nets (`full` → `fast`) |
|---|---|---|
| `fm30d3`, `fm30d3s7`, `fm30d3s11`, `fm30d3s23` | estándar | 0.0375 → 0.15 cada una |
| `fic`, `fics7`, `ficgsk`, `ficd4` | IC | 0.03333 → 0.1 cada una |
| Las otras 20 | — | no corren |

`GET /v1/model` publica esta lista en `modes` ([sección 3.2](#32-get-v1model)). El modo se guarda con el pronóstico (columna `mode`, [sección 6](#6-base-de-datos)) y la respuesta de un pronóstico rápido trae `"mode": "fast"`; uno `full` no trae el campo.

**Medido en el contenedor Docker** con [examples/capture_fast_mode.py](examples/capture_fast_mode.py): el mismo body ([request_example.json](examples/request_example.json), 49 frames, 9 horas, malla completa) se envió una vez sin `mode` y una vez con `"mode": "fast"`. Resultado en [fast_vs_full.json](examples/responses/fast_vs_full.json):

| | `full` | `fast` |
|---|---|---|
| Modelo (`latency_ms`) | 6895.4 ms | 1974.6 ms (0.286 del `full`) |
| `POST` completo visto por el cliente | 25.4 s | 10.7 s |

La pared del cliente salió mucho más alta que en la [sección 7.5](#75-requisitos-y-latencias-medidas) porque en esa corrida la Mac tenía 9937.56 MB de swap en uso (`sysctl vm.swapusage`) y otros clientes llamaban a la misma API; la parte del modelo es la que compara los dos modos. En la prueba funcional de la misma sesión (sección 8), con `cells`, el `POST` rápido tardó 2657.7 ms de modelo y el completo 10885.3 ms.

Diferencia `|fast − full|` en los mismos píxeles (valores de la respuesta, redondeados a 3 decimales):

| Horas | máx RH (%) | máx T (K) | máx U (m/s) | máx V (m/s) | RMS RH / T / U / V |
|---|---|---|---|---|---|
| 03–21 UTC (7 horas, 2450 píxeles cada una) | 2.612 | 0.298 | 0.438 | 0.438 | 0.4627 / 0.0485 / 0.0766 / 0.0694 |
| 00 UTC (2 horas) | 0 | 0 | 0 | 0 | 0 |

A las 00 UTC no hay diferencia porque esa hora sale solo del mapa mix8, que no usa U-Nets. Cuánto score se pierde al promediar menos U-Nets está estimado en la guía del modelo, [sección 10.2](../../docs/guia_completa_del_modelo.md#102-cuántas-u-nets-hacen-falta). Para Kaggle y para las comparaciones con la submission se usa siempre `full`.

### Qué tan fiel es a la submission de Kaggle

[tests/check_equivalence.py](tests/check_equivalence.py) corre en Modal. La última corrida, `api_equiv_r4_fix`, dio los mismos números que `api_equiv_r3`. Para cada uno de los 33 días de test:
- arma la ventana que enviaría un cliente: los frames de `data/test.npz` desde D-1 12 UTC hasta D+1 12 UTC;
- predice las 8 horas del día con el bundle;
- las compara con `final_blend_v10b_mix8_day_w13_fields.npz`.

La tabla muestra el máximo de |diferencia| por variable (RH %, T K, U m/s, V m/s) y el RMS(diferencia)/DEN, con DEN = [25.360, 2.0652, 2.6776, 2.0876]. RMS/DEN es una cota superior del cambio de score de cada variable.

| Comparación | Frames | máx \|dif\| RH / T / U / V | RMS/DEN RH / T / U / V |
|---|---|---|---|
| Mapa final (`blend`) | 262 | 0.0079 / 0.0019 / 0.0026 / 0.0018 | 4.2e-5 / 1.2e-4 / 7.5e-5 / 7.9e-5 |
| Media de U-Nets (`unet`, 03–21 UTC) | 231 | 0.0134 / 0.0030 / 0.0039 / 0.0028 | 7.3e-5 / 2.0e-4 / 1.2e-4 / 1.3e-4 |
| Parte lineal (`lin`, 03–21 UTC) | 231 | 3.1e-5 / 9.2e-5 / 1.5e-5 / 9.0e-6 | 1.6e-7 / 7.9e-6 / 1.8e-7 / 2.1e-7 |
| Ida y vuelta HTTP (las 8 horas del 2024-07-10 y las 00 UTC del 11, con valores redondeados a 3 decimales) | 9 | 0.0058 / 0.0019 / 0.0019 / 0.0018 | |

La prueba contra el contenedor Docker (sección 8) repite la última fila y obtiene los mismos máximos.

**De dónde salen las diferencias:**
- **U-Nets:** la submission guardó las salidas de la GPU en float16 (se entrenó con AMP). La API corre en CPU y float32. El código portado da exactamente lo mismo que `jadnet` en CPU.
- **Parte lineal:** solo hay redondeo de float32.
- **Dos frames de 00 UTC (2 de julio y 1 de agosto), reportados aparte.** El mapa mix8 promedia la RH de las 12 h anteriores. En los datos de test faltan el 1 y el 31 de julio, así que la submission usó las 12 filas anteriores de su línea de tiempo (30 de junio y 30 de julio). La ventana de un cliente no trae esas filas.
  - Con la ventana del cliente, la RH difiere en esos dos frames. El 2 de julio la diferencia máxima es 10.9 y la media 1.5. El 1 de agosto, 8.6 y 1.3. T, U y V coinciden exactamente.
  - Si se repite el 1 de agosto con las filas del 30 de julio que usó la submission, la diferencia es **0**.
  - Con un GFS operativo continuo, esas 12 h siempre existen y no hace falta ningún respaldo.

---

## 2. Cómo se usa en 3 pasos

```mermaid
sequenceDiagram
    participant C as Cliente o frontend
    participant A as API (model-api)
    participant M as Modelo v10b
    participant D as Base (Postgres)
    C->>A: 1. POST /v1/forecasts con 49 frames GFS
    A->>M: predict(frames, horas objetivo)
    M-->>A: mapas 70×35 de RH, T, U y V
    A->>D: guarda forecasts + forecast_maps
    A-->>C: 2. 201 {forecast_id, forecasts, links}
    C->>A: 3. GET links.maps[i].t (en un img src)
    A->>D: lee los mapas guardados
    A-->>C: PNG generado al momento (cacheable, ETag)
```

1. **Enviar el GFS.** El cliente manda `POST /v1/forecasts` con los frames horarios. Con la ventana recomendada son 49 frames.
2. **Recibir el pronóstico.** La API ejecuta el modelo, guarda el resultado y responde `201`. La respuesta trae los mapas como números y un bloque `links` con URLs absolutas a todo lo que se puede pedir después.
3. **Pedir los productos.** Con esas URLs, el front muestra las imágenes PNG o pide la serie de un punto, las alertas o las recomendaciones. Ninguna de estas llamadas vuelve a ejecutar el modelo: todas leen el pronóstico guardado.

### Qué datos hay que enviar

El modelo solo necesita el **pronóstico GFS horario**, con el mismo formato que `X` en `train.npz`.

| Campo | Forma | Unidad | Orden |
|---|---|---|---|
| `rh` | 17×13 | % (humedad relativa a 2 m) | fila 0 = norte, columna 0 = oeste |
| `t` | 17×13 | K (temperatura a 2 m) | igual |
| `u` | 17×13 | m/s (viento a 10 m, componente oeste→este) | igual |
| `v` | 17×13 | m/s (viento a 10 m, componente sur→norte) | igual |

- **Frames:** uno por hora consecutiva desde `start_time`, con un máximo de 96.
- **Horas objetivo:** el modelo predice las horas que puntúa Kaggle, cada 3 h (00, 03, …, 21 UTC).
- **Contexto que necesita cada hora objetivo:**
  - **de 03 a 21 UTC:** desde 12 h antes hasta 12 h después (eso leen las U-Nets), más el día UTC completo (lo usa el MOS de vista diaria);
  - **00 UTC:** solo la calcula el mapa de 00 UTC, que usa las 12 h anteriores y la hora siguiente. No necesita el día completo.
- **Ventana recomendada:** de las 12 UTC del día anterior a las 12 UTC del día siguiente, es decir, 49 frames. Así las 8 horas del día y las 00 UTC del día siguiente tienen su contexto completo.
- **Si no se envía `target_times`,** el servicio elige todas las horas objetivo de la ventana que tienen contexto completo. Con la ventana recomendada son 9. Si la ventana es corta y ninguna hora tiene contexto completo (por ejemplo, solo los 24 frames de un día UTC), la API responde `422`: hay que enviar la ventana recomendada o listar `target_times`. Ver [la ventana de tiempo](#cómo-funciona-la-ventana-de-tiempo-start_time-frames-y-target_times).
- **Si se pide una hora con contexto incompleto,** se acepta con un aviso en `warnings`. Las horas que faltan se rellenan con la hora disponible más cercana, la misma regla del entrenamiento.

**Cliente simulado.** [examples/build_request.py](examples/build_request.py) arma el body de un día a partir de cualquier cubo GFS `.npz`:

```bash
cd backend/app_model
python examples/build_request.py --gfs ../data/test.npz --day 2024-07-10 --out examples/request_example.json
```

El resultado es [examples/request_example.json](examples/request_example.json): 49 frames, del 2024-07-09 12 UTC al 2024-07-11 12 UTC, 365 kB.

### Cómo funciona la ventana de tiempo: start_time, frames y target_times

**La idea clave.** `gfs.start_time` **no** es "el inicio de lo que quiero predecir". Es la **hora válida del primer frame GFS que envías** (el frame 0). La ventana la decide **cuántos frames horarios envías**: el frame `i` vale para `start_time + i` horas. `target_times` son las horas que quieres **de salida**; tienen que estar **dentro de esa ventana** y ser una de las horas UTC que el modelo predice.

```
fin de la ventana = start_time + (n_frames - 1) h
```

- 1 frame con `start_time` `2024-07-09T12:00:00Z` → ventana de `2024-07-09T12:00:00Z` a `2024-07-09T12:00:00Z` (una sola hora).
- 49 frames con el mismo `start_time` → ventana de `2024-07-09T12:00:00Z` a `2024-07-11T12:00:00Z`.

La respuesta lo confirma en `input`: `start_time`, `end_time` (la hora del último frame) y `hours` (el número de frames).

**La ventana recomendada (49 frames) y sus 9 horas de salida**, con D = 10 de julio de 2024:

```
frame     0  3  6  9 12 15 18 21 24 27 30 33 36 39 42 45 48
UTC      12 15 18 21 00 03 06 09 12 15 18 21 00 03 06 09 12
día     |-- 9 jul -||------- 10 jul -------||--- 11 jul --|
salida                *  *  *  *  *  *  *  *  *
         start_time = 2024-07-09T12:00:00Z (frame 0)
         fin        = start_time + 48 h = 2024-07-11T12:00:00Z (frame 48)
```

Las 9 horas (`*`) son 00, 03, 06, 09, 12, 15, 18 y 21 UTC del 10 de julio, más 00 UTC del 11 de julio. Las 12 h antes de las 00 UTC del día D y las 12 h después de las 00 UTC del día D+1 son **solo contexto**: el modelo las lee, pero no las predice.

#### Las reglas, tal como están en el código

1. **Horas que se pueden pedir:** 00, 03, 06, 09, 12, 15, 18 y 21 UTC (`target_hours_utc` de `artifacts/manifest.json`). Otra hora responde `422` con `UTC hour 13 is not predicted (use [0, 3, 6, 9, 12, 15, 18, 21])`. En hora de Lima (UTC−5) son 19:00, 22:00, 01:00, 04:00, 07:00, 10:00, 13:00 y 16:00.
2. **Cada `target_times` debe cumplir `start_time ≤ t ≤ fin`.** Si no, responde `422` con `is outside the GFS window <start_time> to <fin>`.
3. **Contexto de cada hora objetivo.** El modelo no mira solo el frame de la hora pedida; también lee horas vecinas:
   - **03 a 21 UTC:** desde 12 h antes hasta 12 h después (las U-Nets leen desplazamientos de −12 a +12 h) y además el **día UTC completo** de esa hora, de 00 a 23 UTC (el MOS de vista diaria usa la media y el rango diarios; las U-Nets de condición inicial y el kernel ridge leen el primer frame del día).
   - **00 UTC:** desde 12 h antes hasta 1 h después (la calcula solo el mapa de 00 UTC). No necesita el día completo.
4. **Sin `target_times`,** la API elige todas las horas 00–21 UTC de la ventana que tienen su contexto **completo**. Si no hay ninguna, responde `422` con `No target hour of the GFS window has its full context; send a longer window or list target_times`.
5. **Con `target_times`,** acepta cualquier hora válida dentro de la ventana, aunque le falte contexto. En ese caso responde `201` y agrega un aviso en `warnings`: `<hora>: N context hour(s) outside the input window (...); the nearest available hours were used instead, as in training, so the forecast may be less accurate.` Las horas que faltan se reemplazan así:
   - una hora vecina que no se envió → la hora enviada más cercana entre esa hora y la hora objetivo;
   - la media y el rango diarios → se calculan solo con los frames enviados de ese día UTC;
   - el "primer frame del día" → el primer frame enviado de ese día (00 UTC solo si se envió).

   Con un solo frame, todo el contexto es ese mismo frame. El modelo no falla, pero recibe algo distinto de lo que vio al entrenar, y la precisión baja.

#### Qué mando → qué obtengo

Medido en el contenedor con frames constantes y `start_time` `2024-07-09T12:00:00Z` (D = 10 de julio):

| Frames | Ventana (`start_time` → fin) | Sin `target_times` | Con `target_times` (caso medido) | Por qué |
|---|---|---|---|---|
| 1 | 09/07 12Z → 09/07 12Z | `422` `No target hour of the GFS window has its full context…` | Solo se puede pedir `2024-07-09T12:00:00Z` → `201` con aviso `24 context hour(s) outside the input window` | Sirve para ver la forma de la respuesta, no para un pronóstico real |
| 13 | 09/07 12Z → 10/07 00Z | `422` (el mismo mensaje) | `2024-07-10T00:00:00Z` → `201` con aviso `1 context hour(s) outside the input window` | A las 00 UTC les falta la 01 UTC; a las 12–21 UTC del 9/07, el día completo |
| 14 | 09/07 12Z → 10/07 01Z | `201`, 1 hora: `2024-07-10T00:00:00Z`, sin avisos | — | Mínimo sin `target_times`: las 00 UTC tienen de 12 h antes a 1 h después |
| 25 | 09/07 12Z → 10/07 12Z | `201`, 1 hora: `2024-07-10T00:00:00Z`, sin avisos | `2024-07-10T12:00:00Z` → `201` con aviso `12 context hour(s) outside the input window` | Las 03–12 UTC del 10/07 no tienen el día completo: faltan las horas después de las 12 UTC |
| 37 | 09/07 12Z → 11/07 00Z | `201`, 5 horas: 10/07 00, 03, 06, 09 y 12 UTC, sin avisos | — | Las 15, 18 y 21 UTC necesitan 12 h después, hasta 03, 06 y 09 UTC del 11/07 |
| 49 | 09/07 12Z → 11/07 12Z | `201`, 9 horas: de `2024-07-10T00:00:00Z` a `2024-07-11T00:00:00Z`, sin avisos | — | **Ventana recomendada** |

Con `target_times` siempre se puede pedir cualquier hora 00–21 UTC dentro de la ventana; las que no están en la columna "Sin `target_times`" vuelven con aviso.

**¿Por qué 13 frames dan `422` y 14 dan una hora?** Con 13 frames la ventana termina a las 00 UTC del 10/07. Esa hora necesita la 01 UTC, que no está. Las 12, 15, 18 y 21 UTC del 9/07 necesitan su día completo desde las 00 UTC del 9/07, antes de `start_time`. Ninguna hora tiene contexto completo, así que sin `target_times` hay `422`. Con 14 frames llega la 01 UTC y las 00 UTC del 10/07 quedan completas.

**¿Por qué de D-1 12 UTC a D+1 12 UTC?** Es la ventana que da contexto completo a las 8 horas del día D y a las 00 UTC de D+1. Las 00 UTC de D necesitan desde las 12 UTC de D-1. Las 21 UTC de D necesitan hasta las 09 UTC de D+1, y las 00 UTC de D+1, hasta las 01 UTC. El mínimo estricto son 46 frames (hasta 09 UTC de D+1): medido, 46 frames dan las mismas 9 horas y 45 frames dan 8 (se pierden las 21 UTC). Los 49 frames, de 12 a 12 UTC, son los que arma [examples/build_request.py](examples/build_request.py) y los que se usaron para comparar con la submission de Kaggle.

#### Error común: usar `start_time` como "desde cuándo quiero predecir"

Un usuario envió **1 frame** con `start_time` `2024-07-09T12:00:00Z` y `target_times: ["2024-07-10T12:00:00Z"]`, pensando que eso significaba "predecir del 9 al 10 de julio":

```json
{
  "gfs": {"start_time": "2024-07-09T12:00:00Z", "frames": [ {"rh": [[...]], "t": [[...]], "u": [[...]], "v": [[...]]} ]},
  "target_times": ["2024-07-10T12:00:00Z"]
}
```

Respuesta `422`:

<!-- schema: ErrorResponse -->
```json
{"detail": {"message": "Invalid target_times", "errors": ["target_times[0] = 2024-07-10T12:00:00Z is outside the GFS window 2024-07-09T12:00:00Z to 2024-07-09T12:00:00Z"]}}
```

Con 1 frame, la ventana es una sola hora: `2024-07-09T12:00:00Z + (1 − 1) h = 2024-07-09T12:00:00Z`. El 10 de julio a las 12 UTC queda fuera. Tres maneras de corregirlo (todas medidas en el contenedor):

**a) El frame que tienes es el GFS del 10/07 a las 12 UTC:** pon `start_time` `2024-07-10T12:00:00Z`. Ojo: `start_time` no cambia los datos, solo dice a qué hora valen; el frame tiene que ser de verdad el GFS de esa hora.

```
201  input: {"start_time": "2024-07-10T12:00:00Z", "end_time": "2024-07-10T12:00:00Z", "hours": 1}
     forecasts[0].valid_time: "2024-07-10T12:00:00Z"
     warnings: ["2024-07-10T12:00:00Z: 24 context hour(s) outside the input window (the target uses 2024-07-10T00:00:00Z to 2024-07-11T00:00:00Z); the nearest available hours were used instead, as in training, so the forecast may be less accurate."]
```

**b) El frame es del 9/07 a las 12 UTC:** deja `start_time` y pide esa misma hora, `target_times: ["2024-07-09T12:00:00Z"]`.

```
201  input: {"start_time": "2024-07-09T12:00:00Z", "end_time": "2024-07-09T12:00:00Z", "hours": 1}
     forecasts[0].valid_time: "2024-07-09T12:00:00Z"
     warnings: ["2024-07-09T12:00:00Z: 24 context hour(s) outside the input window (the target uses 2024-07-09T00:00:00Z to 2024-07-10T00:00:00Z); the nearest available hours were used instead, as in training, so the forecast may be less accurate."]
```

**c) Quieres de verdad el 10/07 a las 12 UTC:** envía los frames GFS que cubren esa hora y su contexto. Con 25 frames desde `2024-07-09T12:00:00Z`, la hora ya entra en la ventana, pero le falta la tarde del 10/07:

```
201  input: {"start_time": "2024-07-09T12:00:00Z", "end_time": "2024-07-10T12:00:00Z", "hours": 25}
     forecasts[0].valid_time: "2024-07-10T12:00:00Z"
     warnings: ["2024-07-10T12:00:00Z: 12 context hour(s) outside the input window (the target uses 2024-07-10T00:00:00Z to 2024-07-11T00:00:00Z); the nearest available hours were used instead, as in training, so the forecast may be less accurate."]
```

Con 25 frames desde `2024-07-10T00:00:00Z` (hasta `2024-07-11T00:00:00Z`), esa hora tiene todo su contexto: `201` y `warnings: []`. Para el día completo, envía los 49 frames de la ventana recomendada y omite `target_times`.

#### Preguntas frecuentes

**¿Puedo pedir mañana con datos de hoy?** No. El modelo hace *downscaling*: convierte los campos GFS que envías (17×13) en mapas WRF (70×35) **para esas mismas horas**. No pronostica más allá de lo que envías. Para obtener mañana, envía los frames GFS que cubren mañana. El GFS ya es un pronóstico, así que sus frames pueden ser horas futuras: la corrida de hoy del GFS trae frames válidos para mañana y pasado. `start_time` es la hora válida del primero de esos frames.

**¿Qué horas puedo pedir?** Solo 00, 03, 06, 09, 12, 15, 18 y 21 UTC (las horas que puntúa Kaggle), en hora exacta y dentro de la ventana (de `start_time` a `start_time + (n_frames − 1) h`). Sin zona horaria, la hora se lee como UTC. Se aceptan hasta 32 `target_times`; los duplicados se eliminan.

**¿Qué pasa si mando pocas horas de contexto?** Si pides la hora en `target_times`, la API responde `201` igual, con un aviso por hora en `warnings` que dice cuántas horas de contexto faltan y qué rango usa la hora. Las que faltan se reemplazan por las horas enviadas más cercanas, como en el entrenamiento, y la precisión baja. Si no pides `target_times`, la API solo devuelve horas con contexto completo, y responde `422` si no hay ninguna.

---

## 3. Las APIs, una por una

La documentación interactiva (OpenAPI) está en `http://localhost:8000/docs`. Todos los límites, valores por defecto y ejemplos que muestra Swagger funcionan tal cual contra el contenedor; la única excepción es el `forecast_id` de ejemplo, que es ilustrativo y responde `404` (ver [Cómo probar en Swagger](#cómo-probar-en-swagger-paso-a-paso)).

| Método | Ruta | Qué hace |
|---|---|---|
| `GET` | [`/health`](#31-get-health) | Indica si el modelo está cargado y si la base responde. |
| `GET` | [`/v1/model`](#32-get-v1model) | Ficha del modelo y especificación de la entrada y la salida. |
| `GET` | [`/v1/activities`](#33-get-v1activities) | Catálogo de actividades que entiende `recommendations`. |
| `POST` | [`/v1/forecasts`](#34-post-v1forecasts) | Ejecuta el modelo, guarda el pronóstico y lo devuelve con sus links. |
| `GET` | [`/v1/forecasts/{id}`](#35-get-v1forecastsid) | Devuelve un pronóstico guardado, con la malla completa o solo algunas celdas. |
| `DELETE` | [`/v1/forecasts/{id}`](#36-delete-v1forecastsid) | Borra un pronóstico y sus mapas. |
| `GET` | [`/v1/forecasts/{id}/maps/{rh\|t\|wind}.png`](#37-get-v1forecastsidmapsvariablepng) | Mapa PNG de una hora. |
| `GET` | [`/v1/forecasts/{id}/point`](#38-get-v1forecastsidpoint) | Serie del tiempo en un sitio. |
| `GET` | [`/v1/forecasts/{id}/alerts`](#39-get-v1forecastsidalerts) | Helada, viento fuerte y aire seco por área. |
| `GET` | [`/v1/forecasts/{id}/recommendations`](#310-get-v1forecastsidrecommendations) | Mejores horas para una actividad en un sitio. |
| `GET` | [`/v1/forecasts/{id}/frost`](#311-get-v1forecastsidfrost) | Probabilidad de helada por hora: área, celdas o un sitio. |
| `GET` | [`/v1/forecasts/{id}/frost.png`](#312-get-v1forecastsidfrostpng) | Mapa PNG de la probabilidad de helada de una hora. |

**Reglas comunes:**
- **Formato de error:** todos los errores tienen la forma `{"detail": {"message": "...", "errors": ["..."]}}`, con una línea en `errors` por cada dato que falla. En los errores de validación, cada línea empieza con la ubicación del dato (`body.…`, `query.…`, `path.…`).
- **Errores que aplican a todos los endpoints `/v1/forecasts/{id}…`:**
  - `422` si el id no es un UUID: `` "path.forecast_id: Input should be a valid UUID, invalid character: found `n` at 0" ``;
  - `404` si el id no existe o ya se borró: `{"detail": {"message": "Forecast 8e664f93-f11f-4fe2-8534-8370d25142d1 not found", "errors": []}}` (respuesta real, ver [3.6](#36-delete-v1forecastsid));
  - `503` con uno de tres mensajes: `"The model is not loaded"`, `"The database is not configured"` (faltan las variables `DATABASE_*`) o `"The database is unavailable"` (la base está configurada pero no responde). Ejemplo: `{"detail": {"message": "The database is unavailable", "errors": []}}`.
- **Caché:** un pronóstico guardado no cambia nunca. Por eso todos los `GET` de `/v1/forecasts/{id}…` responden con `Cache-Control: public, max-age=31536000, immutable` y un `ETag`. Si el cliente reenvía ese `ETag` en `If-None-Match`, la respuesta es `304` sin body. El `POST` responde `Cache-Control: no-store`.
- **Ejemplos reales:** todos los JSON de esta sección salieron del contenedor Docker con [examples/capture_responses.py](examples/capture_responses.py), que hace el `POST` de [examples/request_example.json](examples/request_example.json) (día 2024-07-10), llama a cada endpoint y borra el pronóstico al final. Donde dice `"…"` la lista o el objeto están recortados; lo que se muestra es idéntico a la respuesta guardada. Las respuestas completas (`<nombre>.response.json`), lo que se envió (`<nombre>.request.json`) y una versión recortada (`<nombre>.trimmed.json`) están en [examples/responses/](examples/responses/). El pronóstico de los ejemplos, `8e664f93-f11f-4fe2-8534-8370d25142d1`, ya se borró, así que su id responde `404`: para probar hay que usar el id de tu propio `POST`. Los ejemplos del modo rápido (`model`, `forecast_create_fast`, `forecast_get_fast_cells`) salieron de [examples/capture_fast_mode.py](examples/capture_fast_mode.py), y los de la probabilidad de helada (`frost`, `frost_risk_site`, `map_frost`, `map_frost_risk` y `frost_error_*`) de [examples/capture_frost.py](examples/capture_frost.py), con su propio pronóstico (`aa16a098-37d6-417c-a99c-48bae0695c52`, también borrado). Los dos scripts borran lo que crean.
- **Los ejemplos se comprueban solos:** cada bloque JSON marcado con `<!-- schema: Modelo capture: nombre -->` se valida contra el modelo de [service/schemas.py](service/schemas.py) y se compara con la respuesta guardada en `examples/responses/` ([tests/test_readme_examples.py](tests/test_readme_examples.py)).

### Dominio del modelo y horas válidas del ejemplo

El modelo cubre una malla WRF fija de **70 filas × 35 columnas** (2450 píxeles de unos 3 km). La fila 0 es el sur y la columna 0 el oeste.

| Dato | Valor | De dónde sale |
|---|---|---|
| Centros de píxel, latitud | -10.2642 a -8.4031 | `wrf_lats` de `artifacts/static.npz` |
| Centros de píxel, longitud | -78.033 a -77.1036 | `wrf_lons` de `artifacts/static.npz` |
| Paso medio de la malla | 0.02697° en latitud, 0.02734° en longitud | ídem |
| **`lat` aceptada** (`point`, `recommendations`) | **-10.2776 a -8.3897, ambos incluidos** | centros extremos ± medio píxel, redondeado hacia adentro (`LAT_RANGE` en `service/core/grid.py`) |
| **`lon` aceptada** | **-78.0466 a -77.0900, ambos incluidos** | ídem (`LON_RANGE`) |
| Altura del terreno por píxel | 115.3 m a 5781.8 m | `dem` de `static.npz` (promedio de cada píxel de 3 km) |

Comprobado contra el contenedor: `lat=-10.2776&lon=-78.0466` responde 200 (píxel 0:0, a 2.101 km) y `lat=-8.3897&lon=-77.09` responde 200 (píxel 69:34, a 2.107 km). Un paso más afuera, `lat=-10.2777` o `lat=-8.3896`, responde 422.

**Las 9 horas válidas (`valid_time`) del pronóstico de ejemplo** (49 frames, de 2024-07-09 12 UTC a 2024-07-11 12 UTC, sin `target_times`):

| # | `valid_time` (UTC) | Hora de Lima |
|---|---|---|
| 1 | `2024-07-10T00:00:00Z` | 09/07 19:00 |
| 2 | `2024-07-10T03:00:00Z` | 09/07 22:00 |
| 3 | `2024-07-10T06:00:00Z` | 10/07 01:00 |
| 4 | `2024-07-10T09:00:00Z` | 10/07 04:00 |
| 5 | `2024-07-10T12:00:00Z` | 10/07 07:00 |
| 6 | `2024-07-10T15:00:00Z` | 10/07 10:00 |
| 7 | `2024-07-10T18:00:00Z` | 10/07 13:00 |
| 8 | `2024-07-10T21:00:00Z` | 10/07 16:00 |
| 9 | `2024-07-11T00:00:00Z` | 10/07 19:00 |

### Lugares de ejemplo dentro del dominio

Coordenadas **aproximadas** de cada lugar (las 8 primeras son los ejemplos de Swagger, `SITES` en `service/schemas.py`). Todas están dentro del dominio. Las columnas de la derecha salen de una llamada real a `GET /v1/forecasts/{id}/point` con el pronóstico de ejemplo: píxel más cercano, su altura (promedio del píxel de 3 km, no la altura exacta del lugar) y la T mínima y máxima de las 9 horas.

| Lugar | `lat` | `lon` | Píxel (fila:col) | Altura del píxel | Distancia al centro del píxel | T mín / máx (2024-07-10) |
|---|---|---|---|---|---|---|
| Huaraz, ciudad | -9.527 | -77.528 | 27:18 | 3187.2 m | 1.733 km | 6.25 / 17.32 °C |
| Carhuaz | -9.282 | -77.646 | 36:14 | 2870.9 m | 1.325 km | 7.17 / 19.94 °C |
| Yungay | -9.139 | -77.744 | 42:11 | 2952.2 m | 1.537 km | 8.21 / 21.32 °C |
| Caraz | -9.048 | -77.810 | 45:8 | 2292.8 m | 0.546 km | 8.67 / 21.31 °C |
| Recuay | -9.722 | -77.456 | 20:21 | 3533.0 m | 0.445 km | 5.6 / 15.81 °C |
| Chavín de Huántar, sitio arqueológico | -9.594 | -77.177 | 25:31 | 3702.7 m | 1.049 km | 2.29 / 10.35 °C |
| Huascarán Sur, cumbre | -9.122 | -77.604 | 42:16 | 5649.4 m | 1.384 km | -4.17 / 6.85 °C |
| Glaciar Pastoruri | -9.920 | -77.180 | 13:31 | 4882.8 m | 0.941 km | -0.37 / 7.76 °C |
| Cátac | -9.804 | -77.430 | 17:22 | 3643.5 m | 0.257 km | 4.69 / 14.86 °C |
| Lagunas de Llanganuco | -9.072 | -77.643 | 44:14 | 4208.3 m | 1.002 km | 0.94 / 7.3 °C |
| Laguna 69 | -9.011 | -77.611 | 46:15 | 4703.1 m | 1.906 km | -0.76 / 6.89 °C |
| Laguna Churup | -9.478 | -77.423 | 29:22 | 4436.3 m | 1.045 km | 0.89 / 8.32 °C |

Lima (`-12.05, -77.04`) queda fuera: responde 422.

### Cómo probar en Swagger, paso a paso

1. **Abrir Swagger.** Con el contenedor arriba (`GET /health` debe decir `"model_loaded": true`), abrir `http://localhost:8000/docs`.
2. **Crear un pronóstico real.** El body completo del ejemplo pesa 365 kB y es incómodo de pegar en Swagger, así que lo más simple es enviarlo con `curl` desde la carpeta `backend/app_model`:
   ```bash
   curl -s -X POST http://localhost:8000/v1/forecasts \
     -H 'content-type: application/json' \
     --data @examples/request_example.json
   ```
   Responde `201` con las 9 horas de arriba y `"warnings": []`. En Swagger también se puede usar `POST /v1/forecasts` → *Try it out* → ejemplo `single_frame`: responde `201`, pero con un aviso de contexto incompleto y una sola hora (`2024-07-10T12:00:00Z`), así que sirve para ver la forma de la respuesta, no para tener un pronóstico real.
   **Modo rápido:** el ejemplo `single_frame_fast` de Swagger es el mismo body con `"mode": "fast"`; la respuesta trae `"mode": "fast"`. Para un pronóstico rápido real, agrega `"mode": "fast"` al body del ejemplo:
   ```bash
   jq '. + {mode: "fast"}' examples/request_example.json | curl -s -X POST http://localhost:8000/v1/forecasts \
     -H 'content-type: application/json' --data @-
   ```
3. **Copiar el `forecast_id`** de la respuesta (también es la última parte de la cabecera `Location`). Cada endpoint de abajo tiene un campo `forecast_id`: pegar ahí ese valor. El que Swagger trae de ejemplo, `00000000-0000-4000-8000-000000000000`, solo muestra el formato y responde `404`.
4. **Mapa PNG.** `GET /v1/forecasts/{forecast_id}/maps/{variable}.png` → `variable` = `t` (o `rh`, `wind`) y `valid_time` = cualquiera de las 9 horas, por ejemplo `2024-07-10T12:00:00Z`. Swagger muestra la imagen.
5. **Serie en un punto.** `GET …/point` → `lat` = `-9.527`, `lon` = `-77.528` (Huaraz) u otro par de la tabla de lugares. En Swagger se puede elegir el mismo lugar en los dos desplegables de ejemplos.
6. **Alertas.** `GET …/alerts` → dejar los valores por defecto (`frost_c` 0, `wind_ms` 12, `dry_rh` 20, `max_elevation_m` vacío) y luego probar `max_elevation_m` = `4000`.
7. **Probabilidad de helada.** `GET …/frost` → dejar `threshold_c` en 0 y luego elegir el ejemplo `frost_risk` (2). Para un sitio, elegir el mismo lugar en los desplegables de `lat` y `lon`; para celdas, `cells` = `35:17,10:5`. El mapa está en `GET …/frost.png` con `valid_time` = `2024-07-10T12:00:00Z`.
8. **Recomendaciones.** `GET …/recommendations` → `activity` = `frost_protection`, `lat` = `-9.122`, `lon` = `-77.604` (Huascarán Sur), o `activity` = `spraying` en Caraz (`-9.048`, `-77.810`).
9. **Borrar el pronóstico de prueba.** `DELETE /v1/forecasts/{forecast_id}` → `204`. Después el mismo id responde `404`. La base es la misma que usa la web, así que conviene borrar todo lo que se crea para probar.

---

### 3.1 `GET /health`

**Qué hace:** indica si el modelo está cargado y si la base de datos responde. No recibe parámetros y no ejecuta el modelo, así que responde al instante.

**Campos**

La request no tiene campos. Campos de la respuesta:

| Campo | Dónde va | Tipo | Unidad | Significado | Mínimo | Máximo | Por defecto | Valores de ejemplo reales |
|---|---|---|---|---|---|---|---|---|
| `status` | body de la respuesta | texto (`ok` o `degraded`) | — | `ok` si el modelo está cargado y la base responde; `degraded` si falla cualquiera de los dos | — | — | — | `"ok"` |
| `model_loaded` | body de la respuesta | booleano | — | Si los pesos del modelo se cargaron al arrancar | — | — | — | `true` |
| `database` | body de la respuesta | texto (`ok` o `unavailable`) | — | `ok` si la base está configurada y responde a un ping; `unavailable` si faltan las variables `DATABASE_*` o la base no responde | — | — | — | `"ok"` |

**Request**

```
GET /health
```

**Response 200** (real, del contenedor):

<!-- schema: HealthResponse capture: health -->
```json
{
  "status": "ok",
  "model_loaded": true,
  "database": "ok"
}
```

**Errores:** ninguno propio. Siempre responde `200` y el estado va en el body: si el modelo no cargó o la base no responde, la respuesta sigue siendo `200` con `"status": "degraded"`.

| Para quién | Qué busca | Ideas de uso |
|---|---|---|
| Operación (Docker) | Saber si el contenedor está sano | El `HEALTHCHECK` del [Dockerfile](Dockerfile) llama a `/health`. |
| Monitoreo (uptime, alertas) | Detectar que el modelo o la base se cayeron sin gastar una corrida del modelo | Alertar cuando `status` pasa a `degraded` y revisar `model_loaded` o `database` para saber cuál falló. |
| `agent-api` en compose | Arrancar solo cuando el modelo está listo | `depends_on: condition: service_healthy`. |

### 3.2 `GET /v1/model`

**Qué hace:** devuelve la ficha del modelo: qué es, sus componentes y pesos, la receta de mezcla, los dos modos (`full` y `fast`) con las U-Nets que corre cada uno, qué entrada GFS espera (malla con latitudes y longitudes, variables, unidades, rangos aceptados, horas de contexto y ventana recomendada) y qué salida WRF devuelve (malla y rango de alturas). Es la referencia para armar el body del `POST /v1/forecasts`.

**Campos**

La request no tiene campos. Campos de la respuesta:

| Campo | Dónde va | Tipo | Unidad | Significado | Mínimo | Máximo | Por defecto | Valores de ejemplo reales |
|---|---|---|---|---|---|---|---|---|
| `name`, `version` | body de la respuesta | texto | — | Nombre y versión del modelo; los mismos que trae `model` en cada pronóstico | — | — | — | `"jadnet-v10b"`, `"2026.12.05"` |
| `description` | body de la respuesta | texto | — | Qué hace el modelo, en una frase (en inglés) | — | — | — | `"Downscaling of hourly GFS forecasts (17 x 13, 0.25 deg) to WRF-like …"` |
| `kaggle_public_score` | body de la respuesta | número | — | Score público en Kaggle de la submission que el servicio reproduce | — | — | — | `0.52618` |
| `recipe` | body de la respuesta | texto | — | Fórmula de mezcla de los componentes, por hora UTC | — | — | — | `"03-21 UTC: out = 0.65 unet + 0.35 lin, …"` |
| `members[]` | body de la respuesta | lista de objetos | — | Componentes del ensamble en modo `full`: `name`, `models` (modelos promediados), `weight` (peso efectivo en la mezcla final), `hours_utc` (horas en que se usa) y `description` | — | — | — | `{"name": "unet_standard", "weight": 0.39, "hours_utc": "03-21", …}` |
| `modes[]` | body de la respuesta | lista de objetos | — | Valores que acepta `mode` en el `POST`: `name` (`full` o `fast`), `default` (cuál se usa si no se envía `mode`), `description`, `unet_count` y `unets` (cada U-Net con `name`, `family` y `weight`, su peso dentro del promedio de U-Nets) | — | — | — | `{"name": "fast", "default": false, "unet_count": 8, …}` |
| `input.grid` | body de la respuesta | objeto | grados | Malla GFS de entrada: `rows` 17, `cols` 13, `row_order` `north_to_south`, `col_order` `west_to_east`, `lats` (17 valores, de −7.25 a −11.25) y `lons` (13 valores, de −79.0 a −76.0) | — | — | — | `"lats": [-7.25, -7.5, …, -11.25]` |
| `input.variables[]` | body de la respuesta | lista de objetos | según variable | Variables de cada frame con `name`, `unit`, `description` y `valid_range` (rango que acepta el `POST`) | — | — | — | `{"name": "rh", "unit": "%", "valid_range": [0.0, 105.0]}` |
| `input.frames` | body de la respuesta | texto | — | Formato de cada frame: cuatro campos `rh`, `t`, `u`, `v` de 17×13 (fila 0 = norte, columna 0 = oeste) | — | — | — | ver respuesta |
| `input.max_frames` | body de la respuesta | entero | frames | Máximo de frames por `POST` | — | — | — | `96` |
| `input.target_hours_utc` | body de la respuesta | lista de enteros | hora UTC | Horas que el modelo predice | — | — | — | `[0, 3, 6, 9, 12, 15, 18, 21]` |
| `input.context_hours_before`, `input.context_hours_after` | body de la respuesta | entero | horas | Horas antes y después de una hora 03–21 UTC que el modelo lee | — | — | — | `12`, `12` |
| `input.needs_full_utc_day` | body de la respuesta | booleano | — | Si una hora 03–21 UTC usa además los 24 frames de su día UTC | — | — | — | `true` |
| `input.context_00_utc` | body de la respuesta | objeto | horas | El mismo contexto para las horas 00 UTC | — | — | — | `{"context_hours_before": 12, "context_hours_after": 1, "needs_full_utc_day": false}` |
| `input.recommended_window` | body de la respuesta | texto | — | Ventana recomendada: 49 frames, de 12 UTC del día anterior a 12 UTC del día siguiente | — | — | — | ver respuesta |
| `output.grid` | body de la respuesta | objeto | grados | Malla WRF de salida: `rows` 70, `cols` 35, `row_order` `south_to_north`, `col_order` `west_to_east`, `lats` (70 centros de píxel, de −10.2642 a −8.4031) y `lons` (35, de −78.033 a −77.1036) | — | — | — | `"lats": [-10.2642, -10.23723, …, -8.4031]` |
| `output.variables[]` | body de la respuesta | lista de objetos | según variable | Variables de salida; `valid_range` es `null` porque la salida no se limita | — | — | — | `{"name": "t", "unit": "K", "valid_range": null}` |
| `output.elevation_range_m` | body de la respuesta | par de números | m | Altura del píxel más bajo y del más alto de la malla WRF | — | — | — | `[115.3, 5781.8]` |

**Request**

```
GET /v1/model
```

**Response 200** (real, del contenedor después de agregar los modos; 7793 bytes; los miembros, las U-Nets del modo `full`, las variables de salida y las listas de latitudes y longitudes están recortados donde dice `"…"`):

<!-- schema: ModelCardResponse capture: model -->
```json
{
  "name": "jadnet-v10b",
  "version": "2026.12.05",
  "description": "Downscaling of hourly GFS forecasts (17 x 13, 0.25 deg) to WRF-like 2 m RH, 2 m T and 10 m wind maps (70 x 35, about 3 km) over the Cordillera Blanca, Peru. Ensemble of 28 U-Nets, 3 kernel ridges, 6 local MOS, a day-view MOS and a dedicated 00 UTC map, exactly as in the best Kaggle submission.",
  "kaggle_public_score": 0.52618,
  "recipe": "03-21 UTC: out = 0.65 unet + 0.35 lin, lin = 0.3333 kernel_ridge + 0.6667 mos, mos = 0.6667 local_mos + 0.3333 day_mos; RH clipped to 0-100 and RH below 25 % moved 0.5 of the way up to it. 00 UTC: out = utc00_map (RH clipped).",
  "members": [
    {
      "name": "unet_standard",
      "models": ["fm30d3", "fm30d3s7", "… 16 modelos"],
      "weight": 0.39,
      "hours_utc": "03-21",
      "description": "16 JADNet U-Nets that correct the bilinear GFS from 5 context hours (fmo3 averages its three overlapping output hours)."
    },
    "… unet_ic (0.26, 03-21 UTC), kernel_ridge (0.11667, 03-21 UTC), local_mos (0.15556, 03-21 UTC), day_mos (0.07778, 03-21 UTC), utc00_map (1.0, 00 UTC)"
  ],
  "modes": [
    {
      "name": "full",
      "default": true,
      "description": "All the U-Nets of the v10b Kaggle submission (default).",
      "unet_count": 28,
      "unets": [{"name": "fm30d3", "family": "standard", "weight": 0.0375}, "… 28 U-Nets: 16 standard de 0.0375 y 12 ic de 0.03333"]
    },
    {
      "name": "fast",
      "default": false,
      "description": "The first 4 standard and the first 4 initial-condition U-Nets of unets/members.json, weights renormalised inside each family (0.6 standard / 0.4 initial-condition kept); the rest of the v10b recipe is unchanged. Faster, and slightly different maps at 03-21 UTC; 00 UTC is identical.",
      "unet_count": 8,
      "unets": [
        {"name": "fm30d3", "family": "standard", "weight": 0.15},
        {"name": "fm30d3s7", "family": "standard", "weight": 0.15},
        {"name": "fm30d3s11", "family": "standard", "weight": 0.15},
        {"name": "fm30d3s23", "family": "standard", "weight": 0.15},
        {"name": "fic", "family": "ic", "weight": 0.1},
        {"name": "fics7", "family": "ic", "weight": 0.1},
        {"name": "ficgsk", "family": "ic", "weight": 0.1},
        {"name": "ficd4", "family": "ic", "weight": 0.1}
      ]
    }
  ],
  "input": {
    "grid": {
      "rows": 17,
      "cols": 13,
      "row_order": "north_to_south",
      "col_order": "west_to_east",
      "lats": [-7.25, -7.5, "… 17 en total", -11.25],
      "lons": [-79.0, -78.75, "… 13 en total", -76.0]
    },
    "variables": [
      {"name": "rh", "unit": "%", "description": "Relative humidity at 2 m", "valid_range": [0.0, 105.0]},
      {"name": "t", "unit": "K", "description": "Air temperature at 2 m", "valid_range": [180.0, 340.0]},
      {"name": "u", "unit": "m/s", "description": "Wind at 10 m, west-to-east component (positive = blowing towards the east)", "valid_range": [-75.0, 75.0]},
      {"name": "v", "unit": "m/s", "description": "Wind at 10 m, south-to-north component (positive = blowing towards the north)", "valid_range": [-75.0, 75.0]}
    ],
    "frames": "One frame per consecutive hour starting at start_time; each frame holds the four fields rh, t, u, v as 17 x 13 lists (row 0 = north, column 0 = west), the layout of X in train.npz.",
    "max_frames": 96,
    "target_hours_utc": [0, 3, 6, 9, 12, 15, 18, 21],
    "context_hours_before": 12,
    "context_hours_after": 12,
    "needs_full_utc_day": true,
    "context_00_utc": {"context_hours_before": 12, "context_hours_after": 1, "needs_full_utc_day": false},
    "recommended_window": "From 12 UTC of the previous day to 12 UTC of the next day (49 hourly frames): it gives the 8 three-hourly targets (00, 03, ..., 21 UTC) of the day, and 00 UTC of the next day, their full context."
  },
  "output": {
    "grid": {
      "rows": 70,
      "cols": 35,
      "row_order": "south_to_north",
      "col_order": "west_to_east",
      "lats": [-10.2642, -10.23723, "… 70 en total", -8.4031],
      "lons": [-78.033, -78.00566, "… 35 en total", -77.1036]
    },
    "variables": [{"name": "rh", "unit": "%", "description": "Relative humidity at 2 m", "valid_range": null}, "… t, u, v, también con valid_range null"],
    "elevation_range_m": [115.3, 5781.8]
  }
}
```

La respuesta completa está en [examples/responses/model.response.json](examples/responses/model.response.json).

**Errores**

| Código | Cuándo | Ejemplo real de `detail` |
|---|---|---|
| 503 | El modelo no está cargado | `{"message": "The model is not loaded", "errors": []}` |

| Para quién | Qué busca | Ideas de uso |
|---|---|---|
| Desarrolladores de clientes | Qué malla, orden, unidades, rangos y cuántas horas de contexto hay que enviar | Validar el GFS en el cliente con `input.variables[].valid_range` antes de hacer el `POST`. |
| Desarrolladores del frontend | Ubicar cada píxel WRF en un mapa | Usar `output.grid.lats` y `output.grid.lons` como centros de píxel y `elevation_range_m` para la escala de alturas. |
| Investigadores y jurado | Trazabilidad del modelo | Ver qué modelos componen el ensamble, sus pesos y el score de Kaggle, y qué U-Nets corre el modo rápido. |

### 3.3 `GET /v1/activities`

**Qué hace:** lista las 6 actividades que acepta `GET /v1/forecasts/{id}/recommendations`, cada una con a quién sirve, qué condiciones busca y los límites de cada regla. Las reglas son heurísticas transparentes aplicadas al pronóstico del modelo; no son un modelo entrenado. No necesita el modelo ni la base.

**Campos**

La request no tiene campos. Campos de la respuesta:

| Campo | Dónde va | Tipo | Unidad | Significado | Mínimo | Máximo | Por defecto | Valores de ejemplo reales |
|---|---|---|---|---|---|---|---|---|
| `method` | body de la respuesta | texto | — | Cómo se puntúa cada hora, cómo se arman las mejores ventanas, la fórmula de sensación térmica y la zona horaria local (en inglés) | — | — | — | `"Rule-based heuristic on the model forecast at the nearest WRF pixel, …"` |
| `activities[].id` | body de la respuesta | texto | — | Identificador que se pasa en `activity` de `recommendations` | — | — | — | `"spraying"`, `"frost_protection"`, `"mountaineering"`, `"drone_flight"`, `"crop_drying"`, `"outdoor_works"` |
| `activities[].name` | body de la respuesta | texto | — | Nombre de la actividad, en español | — | — | — | `"Fumigación y aplicación de agroquímicos"` |
| `activities[].for_whom` | body de la respuesta | texto | — | A quién sirve | — | — | — | `"Agricultores, cooperativas y técnicos agrícolas"` |
| `activities[].looks_for` | body de la respuesta | texto | — | Qué condiciones busca | — | — | — | `"Viento suave sin calma (evita deriva e inversión), …"` |
| `activities[].rules[].variable` | body de la respuesta | texto | — | Variable que mide la regla: `wind_speed_ms`, `t_c`, `rh` o `wind_chill_c` | — | — | — | `"wind_speed_ms"` |
| `activities[].rules[].unit` | body de la respuesta | texto | — | Unidad de los límites | — | — | — | `"m/s"`, `"°C"`, `"%"` |
| `activities[].rules[].label` | body de la respuesta | texto | — | Nombre corto de la regla, en español | — | — | — | `"viento"`, `"sin helada"` |
| `activities[].rules[].ideal_min`, `ideal_max` | body de la respuesta | número o `null` | la de `unit` | Rango ideal (la regla suma 1); `null` deja ese lado abierto | — | — | — | `1.0`, `4.0` |
| `activities[].rules[].tolerated_min`, `tolerated_max` | body de la respuesta | número o `null` | la de `unit` | Rango tolerado (la regla suma 0.5); fuera de él la regla falla | — | — | — | `1.0`, `5.0` |

Todos los límites son inclusivos. La respuesta siempre trae los cuatro límites de cada regla, con `null` en los lados abiertos.

**Request**

```
GET /v1/activities
```

**Response 200** (real, del contenedor; solo la primera de las 6 actividades):

<!-- schema: ActivitiesResponse capture: activities -->
```json
{
  "method": "Rule-based heuristic on the model forecast at the nearest WRF pixel, not a trained model. Each rule scores 1 inside its ideal range, 0.5 inside its tolerated range and 0 outside (inclusive bounds). An hour scores 0 if any rule fails, otherwise the mean of its rule scores; status good = every rule ideal, fair = every rule at least tolerated, poor = some rule fails. best_windows merges consecutive good hours (3 h apart), or fair hours when none is good, best first (most hours, then highest score, then earliest). Wind chill follows the Environment Canada / NWS formula (T <= 10 °C and wind >= 4.8 km/h, otherwise it equals T). Local time is America/Lima (UTC-5, no daylight saving).",
  "activities": [
    {
      "id": "spraying",
      "name": "Fumigación y aplicación de agroquímicos",
      "for_whom": "Agricultores, cooperativas y técnicos agrícolas",
      "looks_for": "Viento suave sin calma (evita deriva e inversión), temperatura templada, humedad media y sin helada",
      "rules": [
        {"variable": "wind_speed_ms", "unit": "m/s", "label": "viento", "ideal_min": 1.0, "ideal_max": 4.0, "tolerated_min": 1.0, "tolerated_max": 5.0},
        {"variable": "t_c", "unit": "°C", "label": "temperatura", "ideal_min": 10.0, "ideal_max": 25.0, "tolerated_min": 8.0, "tolerated_max": 28.0},
        {"variable": "rh", "unit": "%", "label": "humedad", "ideal_min": 50.0, "ideal_max": 80.0, "tolerated_min": 40.0, "tolerated_max": 85.0},
        {"variable": "t_c", "unit": "°C", "label": "sin helada", "ideal_min": 0.0, "ideal_max": null, "tolerated_min": 0.0, "tolerated_max": null}
      ]
    },
    "… frost_protection, mountaineering, drone_flight, crop_drying, outdoor_works"
  ]
}
```

La respuesta completa está en [examples/responses/activities.response.json](examples/responses/activities.response.json).

**Errores:** ninguno propio. No depende del modelo ni de la base, así que responde `200` aunque `/health` diga `degraded`.

| Para quién | Qué busca | Ideas de uso |
|---|---|---|
| Frontend web o app | Armar el selector de actividades sin escribir los textos a mano | Mostrar `name` y `looks_for` en el menú y enviar `id` a `recommendations`. |
| Usuarios finales y técnicos | Saber qué umbrales hay detrás de una recomendación | Mostrar la tabla de reglas junto al resultado. |
| Agente conversacional | Explicar por qué una hora es buena o mala | Citar el `label` y los límites de la regla que falló. |

### 3.4 `POST /v1/forecasts`

**Qué hace:** ejecuta el modelo sobre frames GFS horarios consecutivos, guarda el pronóstico (mapas de 70×35 de humedad, temperatura y viento para cada hora pedida) y lo devuelve con links absolutos a todos los productos. Es el único endpoint que ejecuta el modelo; los demás leen lo guardado.

**Campos**

| Campo | Dónde va | Tipo | Unidad | Significado | Mínimo | Máximo | Por defecto | Valores de ejemplo reales que funcionan |
|---|---|---|---|---|---|---|---|---|
| `gfs.start_time` | body, obligatorio | fecha y hora ISO 8601 | UTC | Hora válida del primer frame (no "el inicio de lo que quiero predecir"; ver [la ventana de tiempo](#cómo-funciona-la-ventana-de-tiempo-start_time-frames-y-target_times)). Debe ser una hora exacta (sin minutos ni segundos); sin zona horaria se lee como UTC | — | — | — (obligatorio) | `"2024-07-09T12:00:00Z"` |
| `gfs.frames` | body, obligatorio | lista de frames | 1 frame = 1 hora | Un frame por hora consecutiva desde `start_time`: el frame `i` vale para `start_time + i` horas | 1 (solo con `target_times`; sin `target_times`, 14) | 96 | — (obligatorio) | 49 frames de `2024-07-09T12:00:00Z` a `2024-07-11T12:00:00Z` ([request_example.json](examples/request_example.json)) |
| `gfs.frames[i].rh` | body, dentro de cada frame | matriz 17×13 de números | % | Humedad relativa a 2 m. Fila 0 = norte (−7.25°), fila 16 = sur (−11.25°); columna 0 = oeste (−79.0°), columna 12 = este (−76.0°) | 0 | 105 | — | entre 15.0 y 100.0 en el ejemplo; fila 0 del frame 0 empieza `[48.0, 51.0, 83.0, …]` |
| `gfs.frames[i].t` | body, dentro de cada frame | matriz 17×13 de números | K | Temperatura del aire a 2 m, en kelvin (°C + 273.15) | 180 | 340 | — | entre 265.75 y 306.75 en el ejemplo; `[288.15, 292.55, 280.15, …]` |
| `gfs.frames[i].u` | body, dentro de cada frame | matriz 17×13 de números | m/s | Viento a 10 m, componente oeste→este (positivo = sopla hacia el este) | −75 | 75 | — | entre −5.905 y 6.39 en el ejemplo; `[-2.4939792, -3.1886623, -2.999879, …]` |
| `gfs.frames[i].v` | body, dentro de cada frame | matriz 17×13 de números | m/s | Viento a 10 m, componente sur→norte (positivo = sopla hacia el norte) | −75 | 75 | — | entre −6.414 y 9.206 en el ejemplo; `[-1.110391, -1.9159416, -1.3988664, …]` |
| `target_times` | body, opcional | lista de fechas y horas ISO 8601 | UTC | Horas a predecir. Cada una debe ser hora exacta, una de 00, 03, 06, 09, 12, 15, 18 o 21 UTC, y estar dentro de la ventana (de `start_time` a `start_time + (n_frames − 1) h`; si no, `422`, ver [la ventana de tiempo](#cómo-funciona-la-ventana-de-tiempo-start_time-frames-y-target_times)). Se eliminan duplicados y vuelven en orden creciente | 1 elemento | 32 elementos | todas las horas de la ventana que tienen su contexto completo | `["2024-07-10T12:00:00Z"]`, `["2024-07-10T00:00:00Z", "2024-07-10T12:00:00Z"]` (los dos ejemplos de Swagger) |
| `cells` | body, opcional | lista de `{row, col}` | píxel WRF | Píxeles a devolver. Se eliminan duplicados y se ordenan por fila y columna | 1 elemento | 2450 elementos (70×35) | la malla completa de 70×35 | `[{"row": 35, "col": 17}, {"row": 10, "col": 5}]` |
| `cells[].row` | body, dentro de cada celda | entero | fila WRF | Fila de la malla WRF: 0 = sur (lat −10.2642), 69 = norte (lat −8.4031) | 0 | 69 | — | `35` (lat −9.32016), `10` (lat −9.99448) |
| `cells[].col` | body, dentro de cada celda | entero | columna WRF | Columna de la malla WRF: 0 = oeste (lon −78.033), 34 = este (lon −77.1036) | 0 | 34 | — | `17` (lon −77.5683), `5` (lon −77.89632) |
| `client_reference` | body, opcional | texto | — | Texto libre que se guarda con el pronóstico y vuelve en la respuesta (por ejemplo, el id de tu sitio o tarea) | 0 caracteres | 128 caracteres | `null` (no se devuelve el campo) | `"farm-huaraz-001"`, `"example-2024-07-10"` |
| `mode` | body, opcional | texto (`full` o `fast`) | — | `full`: las 28 U-Nets, el modelo de Kaggle. `fast`: solo las 4 primeras U-Nets estándar y las 4 primeras IC de `members.json`, con sus pesos reescalados dentro de cada familia (se mantiene 0.6 / 0.4); el resto de la receta no cambia. Se guarda con el pronóstico ([modo rápido](#modo-rápido-mode-fast)) | — | — | `"full"` (sin `mode`, la respuesta es igual que antes de que existiera el campo) | `"full"`, `"fast"` |

No se aceptan campos extra, ni NaN ni infinitos en los frames. Las latitudes y longitudes de cada fila y columna salen de `GET /v1/model` (`input.grid` para el GFS y `output.grid` para el WRF).

**Cuántos frames enviar y qué horas se predicen.** Cada hora que se predice lee frames alrededor suyo (ver `GET /v1/model`):

- Una hora de 03 a 21 UTC usa desde 12 h antes hasta 12 h después, y además los 24 frames de su día UTC.
- Una hora 00 UTC usa desde 12 h antes hasta 1 h después.

Si se omite `target_times`, se predicen solo las horas de la ventana que tienen todo ese contexto. La ventana recomendada son 49 frames, de 12 UTC del día anterior a 12 UTC del día siguiente. Con el ejemplo (`start_time` `2024-07-09T12:00:00Z`, 49 frames) se predicen estas 9 horas, sin avisos:

`2024-07-10T00:00:00Z`, `2024-07-10T03:00:00Z`, `2024-07-10T06:00:00Z`, `2024-07-10T09:00:00Z`, `2024-07-10T12:00:00Z`, `2024-07-10T15:00:00Z`, `2024-07-10T18:00:00Z`, `2024-07-10T21:00:00Z` y `2024-07-11T00:00:00Z`.

Medido en el contenedor con los primeros frames del mismo ejemplo y sin `target_times`: 13 frames responden `422`; 14 frames (12 UTC a 01 UTC del día siguiente) dan solo `2024-07-10T00:00:00Z`; 37 frames dan de `2024-07-10T00:00:00Z` a `2024-07-10T12:00:00Z`.

Si se pasa `target_times`, se predice cualquier hora válida de la ventana aunque le falte contexto. En ese caso se usan las horas disponibles más cercanas, como en el entrenamiento, y `warnings` lo avisa. Así funciona el ejemplo `single_frame` de `/docs`: un solo frame constante (RH 65 %, T 283 K, U −2 m/s, V 1.5 m/s) válido a `2024-07-10T12:00:00Z`, con `target_times: ["2024-07-10T12:00:00Z"]`, las celdas `35:17` y `10:5` y `client_reference` `farm-huaraz-001`, responde `201` con un aviso. Sirve para ver la forma del body y de la respuesta, no para un pronóstico real: para eso está [examples/request_example.json](examples/request_example.json). Sin `target_times`, ese mismo body de un frame responde `422`. Qué frames mandar para cada caso, y el error más común con `start_time`, están en [Cómo funciona la ventana de tiempo](#cómo-funciona-la-ventana-de-tiempo-start_time-frames-y-target_times).

**Request** (el body de [examples/request_example.json](examples/request_example.json), tal cual se envió; los frames están recortados donde dice `"…"`):

<!-- schema: ForecastRequest capture: request_example -->
```json
{
  "gfs": {
    "start_time": "2024-07-09T12:00:00Z",
    "frames": [
      {
        "rh": [[48.0, 51.0, 83.0, "… 13 valores por fila"], "… 17 filas"],
        "t": [[288.15, 292.55, 280.15, "… 13 valores por fila"], "… 17 filas"],
        "u": [[-2.4939792, -3.1886623, -2.999879, "… 13 valores por fila"], "… 17 filas"],
        "v": [[-1.110391, -1.9159416, -1.3988664, "… 13 valores por fila"], "… 17 filas"]
      },
      "… 49 frames, uno por hora, de 2024-07-09T12:00:00Z a 2024-07-11T12:00:00Z"
    ]
  },
  "client_reference": "example-2024-07-10"
}
```

**Response 201** (real, del contenedor). Cabeceras reales: `location: /v1/forecasts/8e664f93-f11f-4fe2-8534-8370d25142d1` (ruta relativa) y `cache-control: no-store`. Como el request no trae `cells`, el body trae la malla completa (620025 bytes; completo en [forecast_create.response.json](examples/responses/forecast_create.response.json)). Aquí se muestra recortado: la primera de las 9 horas, de cada matriz de 70×35 los dos primeros valores de la primera fila, y el primer mapa de `links.maps`:

<!-- schema: ForecastResponse capture: forecast_create -->
```json
{
  "forecast_id": "8e664f93-f11f-4fe2-8534-8370d25142d1",
  "created_at": "2026-12-05T21:29:07.675003Z",
  "model": {"name": "jadnet-v10b", "version": "2026.12.05"},
  "client_reference": "example-2024-07-10",
  "input": {"start_time": "2024-07-09T12:00:00Z", "end_time": "2024-07-11T12:00:00Z", "hours": 49},
  "latency_ms": 7094.3,
  "units": {"rh": "%", "t": "K", "u": "m/s", "v": "m/s"},
  "grid": {
    "rows": 70,
    "cols": 35,
    "row_order": "south_to_north",
    "col_order": "west_to_east",
    "lats": [-10.2642, -10.23723, "… 70 en total"],
    "lons": [-78.033, -78.00566, "… 35 en total"]
  },
  "warnings": [],
  "forecasts": [
    {
      "valid_time": "2024-07-10T00:00:00Z",
      "summary": {
        "rh": {"min": 25.237, "mean": 68.245, "max": 100.0},
        "t": {"min": 277.053, "mean": 282.539, "max": 291.142},
        "u": {"min": -3.349, "mean": -0.003, "max": 2.024},
        "v": {"min": -2.741, "mean": 0.092, "max": 4.391}
      },
      "grid": {
        "rh": [[87.809, 85.075, "… 35 columnas"], "… 70 filas"],
        "t": [[289.045, 289.015, "… 35 columnas"], "… 70 filas"],
        "u": [[-0.568, -0.28, "… 35 columnas"], "… 70 filas"],
        "v": [[4.391, 3.957, "… 35 columnas"], "… 70 filas"]
      }
    },
    "… 8 horas más: 2024-07-10 03, 06, 09, 12, 15, 18, 21 UTC y 2024-07-11 00 UTC"
  ],
  "links": {
    "self": "http://localhost:8000/v1/forecasts/8e664f93-f11f-4fe2-8534-8370d25142d1",
    "maps": [
      {"valid_time": "2024-07-10T00:00:00Z", "rh": "http://localhost:8000/v1/forecasts/8e664f93-f11f-4fe2-8534-8370d25142d1/maps/rh.png?valid_time=2024-07-10T00%3A00%3A00Z", "t": "http://localhost:8000/v1/forecasts/8e664f93-f11f-4fe2-8534-8370d25142d1/maps/t.png?valid_time=2024-07-10T00%3A00%3A00Z", "wind": "http://localhost:8000/v1/forecasts/8e664f93-f11f-4fe2-8534-8370d25142d1/maps/wind.png?valid_time=2024-07-10T00%3A00%3A00Z"},
      "… una entrada por hora, en el orden de forecasts"
    ],
    "point": "http://localhost:8000/v1/forecasts/8e664f93-f11f-4fe2-8534-8370d25142d1/point?lat={lat}&lon={lon}",
    "alerts": "http://localhost:8000/v1/forecasts/8e664f93-f11f-4fe2-8534-8370d25142d1/alerts",
    "recommendations": "http://localhost:8000/v1/forecasts/8e664f93-f11f-4fe2-8534-8370d25142d1/recommendations?activity={activity}&lat={lat}&lon={lon}",
    "activities": "http://localhost:8000/v1/activities"
  }
}
```

Campos de la respuesta:

| Campo | Dónde va | Tipo | Unidad | Significado | Valores de ejemplo reales |
|---|---|---|---|---|---|
| `forecast_id` | body | UUID | — | Id del pronóstico guardado; también es la última parte de `Location` | `"8e664f93-f11f-4fe2-8534-8370d25142d1"` |
| `created_at` | body | fecha y hora ISO 8601 | UTC | Cuándo se guardó | `"2026-12-05T21:29:07.675003Z"` |
| `model` | body | objeto | — | Nombre y versión del modelo que lo produjo | `{"name": "jadnet-v10b", "version": "2026.12.05"}` |
| `client_reference` | body | texto | — | El texto enviado; si no se envió, el campo no aparece | `"example-2024-07-10"` |
| `mode` | body, solo en modo rápido | texto | — | `"fast"` si el pronóstico se hizo en modo rápido. En modo `full` (el de siempre) el campo no aparece, así que esas respuestas no cambiaron | `"fast"` (sección [modo rápido](#modo-rápido-mode-fast)) |
| `input` | body | objeto | UTC, horas | Ventana GFS usada: `start_time`, `end_time` (hora del último frame) y `hours` (número de frames) | `{"start_time": "2024-07-09T12:00:00Z", "end_time": "2024-07-11T12:00:00Z", "hours": 49}` |
| `latency_ms` | body | número | ms | Tiempo que tardó el modelo, sin contar la validación del body, el guardado ni el envío | `7094.3` |
| `units` | body | objeto | — | Unidad de cada variable de salida | `{"rh": "%", "t": "K", "u": "m/s", "v": "m/s"}` |
| `grid` | body, solo sin `cells` | objeto | grados | La malla WRF (`rows`, `cols`, `row_order`, `col_order`, `lats`, `lons`), igual que `output.grid` de `GET /v1/model` | — |
| `warnings` | body | lista de textos | — | Un aviso por cada hora a la que le faltó contexto; vacía si no hubo | `[]` |
| `forecasts[].valid_time` | body | fecha y hora ISO 8601 | UTC | Hora predicha | `"2024-07-10T00:00:00Z"` |
| `forecasts[].summary` | body | objeto | según variable | Mínimo, media y máximo de `rh`, `t`, `u` y `v` sobre toda la malla, aunque se pidan solo algunas celdas | `"t": {"min": 277.053, "mean": 282.539, "max": 291.142}` |
| `forecasts[].cells[]` | body, solo con `cells` | lista de objetos | grados, m, según variable | Por píxel pedido: `row`, `col`, `lat`, `lon` (centro del píxel), `elevation_m` (altura del terreno) y los valores `rh`, `t`, `u`, `v` | `{"row": 35, "col": 17, "lat": -9.32016, "lon": -77.5683, "elevation_m": 3080.9, "rh": 64.576, "t": 279.097, "u": 1.473, "v": 0.61}` (de la sección 3.5) |
| `forecasts[].grid` | body, solo sin `cells` | objeto | según variable | Cuatro matrices `rh`, `t`, `u`, `v` de 70×35 (fila 0 = sur, columna 0 = oeste) | — |
| `links.self` | body | URL | — | Este pronóstico (`GET` para leerlo de nuevo, `DELETE` para borrarlo) | ver respuesta |
| `links.maps[]` | body | lista de objetos | — | Por hora: `valid_time` y las URL de los PNG `rh`, `t` y `wind`, listas para `<img src>`; `links.maps[i]` corresponde a `forecasts[i]` | ver respuesta |
| `links.point`, `links.recommendations` | body | plantilla de URL | — | Hay que reemplazar `{lat}`, `{lon}` y `{activity}` antes de llamarlas | ver respuesta |
| `links.alerts`, `links.activities` | body | URL | — | Alertas con los umbrales por defecto y catálogo de actividades | ver respuesta |

Las celdas vuelven ordenadas por fila y columna, no en el orden enviado: en el ejemplo, `10:5` sale antes que `35:17`. Conviene leer `row` y `col` de cada celda en lugar de confiar en su posición. Con dos celdas y 9 horas la respuesta pesa 8941 bytes (sección 3.5); sin `cells` (malla completa), 620025 bytes.

**Response 201 en modo rápido** (real, del contenedor: el mismo body con `"mode": "fast"` agregado; cabeceras `location: /v1/forecasts/aa4e0013-1562-4eae-b378-adfc48eacd04` y `cache-control: no-store`; 620130 bytes, completo en [forecast_create_fast.response.json](examples/responses/forecast_create_fast.response.json); ese pronóstico ya se borró). La única diferencia de forma con el `full` es el campo `mode`. La hora 00 UTC es idéntica a la del `full`; las de 03 a 21 UTC cambian un poco ([modo rápido](#modo-rápido-mode-fast)):

<!-- schema: ForecastResponse capture: forecast_create_fast -->
```json
{
  "forecast_id": "aa4e0013-1562-4eae-b378-adfc48eacd04",
  "created_at": "2026-12-05T23:24:21.635585Z",
  "model": {"name": "jadnet-v10b", "version": "2026.12.05"},
  "client_reference": "example-2024-07-10",
  "mode": "fast",
  "input": {"start_time": "2024-07-09T12:00:00Z", "end_time": "2024-07-11T12:00:00Z", "hours": 49},
  "latency_ms": 1974.6,
  "units": {"rh": "%", "t": "K", "u": "m/s", "v": "m/s"},
  "grid": {"…": "igual que en el full"},
  "warnings": [],
  "forecasts": [
    {
      "valid_time": "2024-07-10T00:00:00Z",
      "summary": {
        "rh": {"min": 25.237, "mean": 68.245, "max": 100.0},
        "t": {"min": 277.053, "mean": 282.539, "max": 291.142},
        "u": {"min": -3.349, "mean": -0.003, "max": 2.024},
        "v": {"min": -2.741, "mean": 0.092, "max": 4.391}
      },
      "grid": {
        "rh": [[87.809, 85.075, "… 35 columnas"], "… 70 filas"],
        "t": [[289.045, 289.015, "… 35 columnas"], "… 70 filas"],
        "u": [[-0.568, -0.28, "… 35 columnas"], "… 70 filas"],
        "v": [[4.391, 3.957, "… 35 columnas"], "… 70 filas"]
      }
    },
    "… 8 horas más: 2024-07-10 03, 06, 09, 12, 15, 18, 21 UTC y 2024-07-11 00 UTC"
  ],
  "links": {"…": "igual que en el full, con este forecast_id"}
}
```

Ejemplo real de `warnings` del ejemplo `single_frame` de `/docs` (un solo frame y `target_times: ["2024-07-10T12:00:00Z"]`; respondió `201` con una sola hora, `2024-07-10T12:00:00Z`):

```json
["2024-07-10T12:00:00Z: 24 context hour(s) outside the input window (the target uses 2024-07-10T00:00:00Z to 2024-07-11T00:00:00Z); the nearest available hours were used instead, as in training, so the forecast may be less accurate."]
```

**Errores** (respuestas reales del contenedor):

| Código | Cuándo | Ejemplo real de `detail` |
|---|---|---|
| 422 | Un valor fuera de rango (aquí `t` = 100 K en el frame 1, fila 3, columna 4) | `{"message": "Invalid request", "errors": ["body.gfs.frames.1.t.3.4: Input should be greater than or equal to 180"]}` |
| 422 | Una matriz con forma incorrecta (16 filas en lugar de 17) | `{"message": "Invalid request", "errors": ["body.gfs.frames.0.rh: List should have at least 17 items after validation, not 16"]}` |
| 422 | Más de 96 frames | `{"message": "Invalid request", "errors": ["body.gfs.frames: List should have at most 96 items after validation, not 98"]}` |
| 422 | `start_time` que no es hora exacta | `{"message": "Invalid request", "errors": ["body.gfs.start_time: Value error, 2024-07-09T12:30:00+00:00 is not a whole hour"]}` |
| 422 | Celda fuera de la malla | `{"message": "Invalid request", "errors": ["body.cells.0.row: Input should be less than or equal to 69"]}` |
| 422 | `mode` que no es `full` ni `fast` (aquí `"turbo"`, [log](examples/responses/forecast_create_invalid_mode.log)) | `{"message": "Invalid request", "errors": ["body.mode: Input should be 'full' or 'fast'"]}` |
| 422 | `client_reference` de más de 128 caracteres | `{"message": "Invalid request", "errors": ["body.client_reference: String should have at most 128 characters"]}` |
| 422 | Hora que el modelo no predice. Ver [la ventana de tiempo](#cómo-funciona-la-ventana-de-tiempo-start_time-frames-y-target_times) | `{"message": "Invalid target_times", "errors": ["target_times[0] = 2024-07-10T04:00:00Z: UTC hour 04 is not predicted (use [0, 3, 6, 9, 12, 15, 18, 21])"]}` |
| 422 | `target_times` fuera de la ventana (la ventana termina en `start_time + (n_frames − 1) h`). Ver [la ventana de tiempo](#cómo-funciona-la-ventana-de-tiempo-start_time-frames-y-target_times) | `{"message": "Invalid target_times", "errors": ["target_times[0] = 2024-07-12T03:00:00Z is outside the GFS window 2024-07-09T12:00:00Z to 2024-07-11T12:00:00Z"]}` |
| 422 | Sin `target_times` y ninguna hora de la ventana tiene su contexto completo (pasa con 1 frame, con 13 frames o con 24 frames de un solo día UTC). Ver [la ventana de tiempo](#cómo-funciona-la-ventana-de-tiempo-start_time-frames-y-target_times) | `{"message": "No target hour of the GFS window has its full context; send a longer window or list target_times", "errors": ["03-21 UTC targets: frames from 12 h before to 12 h after the target and its whole UTC day", "00 UTC targets: frames from 12 h before to 1 h after the target", "From 12 UTC of the previous day to 12 UTC of the next day (49 hourly frames): it gives the 8 three-hourly targets (00, 03, ..., 21 UTC) of the day, and 00 UTC of the next day, their full context."]}` |
| 503 | El modelo no está cargado | `{"message": "The model is not loaded", "errors": []}` |
| 503 | Faltan las variables `DATABASE_*`; el modelo no llega a correr | `{"message": "The database is not configured", "errors": []}` |
| 503 | El modelo corrió pero la base no responde al guardar | `{"message": "The forecast was computed but could not be stored; the database is unavailable", "errors": []}` |

| Para quién | Qué busca | Ideas de uso |
|---|---|---|
| Integradores (un cron que baja el GFS operativo) | Un pronóstico diario automático | Un `POST` por día con la ventana recomendada de 49 frames; después compartir el `forecast_id` o sus links. |
| Defensa civil y gobiernos regionales | Alimentar su sistema de alerta temprana | Pedir la malla completa de 70×35 y cruzarla con sus capas (cultivos, centros poblados). |
| Investigadores y tesistas | Validar el downscaling contra estaciones | Pedir con `cells` los píxeles de cada estación y comparar con sus mediciones. |
| Mineras, hidroeléctricas y fincas | Seguir solo sus sitios | Pedir sus píxeles con `cells` y guardar el id en `client_reference`; la respuesta pesa pocos kB. |
| Apps y bots que no pueden esperar | Una respuesta en menos tiempo | `"mode": "fast"`: 8 U-Nets en lugar de 28, con mapas casi iguales ([modo rápido](#modo-rápido-mode-fast)). |

### 3.5 `GET /v1/forecasts/{id}`

**Qué hace:** devuelve un pronóstico guardado con el mismo body que el `POST`, incluido `links`, con la malla completa o solo algunas celdas. No vuelve a ejecutar el modelo.

**Campos**

| Campo | Dónde va | Tipo | Unidad | Significado | Mínimo | Máximo | Por defecto | Valores de ejemplo reales que funcionan |
|---|---|---|---|---|---|---|---|---|
| `id` | ruta, obligatorio | UUID (8-4-4-4-12 dígitos hexadecimales) | — | `forecast_id` devuelto por el `POST` (también la última parte de `Location`) | — | — | — (obligatorio) | el `forecast_id` de tu propio `POST`; el del ejemplo ya se borró |
| `cells` | query, opcional | texto: pares `fila:columna` separados por comas | píxel WRF | Píxeles a devolver; fila 0–69 (0 = sur), columna 0–34 (0 = oeste). Se eliminan duplicados y se ordenan por fila y columna | 1 par | 2450 pares | la malla completa | `35:17,10:5`, `0:0,69:34` |
| `If-None-Match` | cabecera, opcional | texto | — | `ETag` de una respuesta anterior; si coincide, la respuesta es `304` sin body. También vale `W/"<etag>"` o `*` | — | — | — | el `ETag` de tu propia respuesta anterior a la misma URL; cambia con cada pronóstico, así que el de abajo (`"673fa89d5dbfa0b899c9eded2f660596"`, del pronóstico de ejemplo ya borrado) no sirve para otro id |

**Request**

```http
GET /v1/forecasts/{id}?cells=35:17,10:5
```

**Response 200** (real, del contenedor; 8941 bytes). Es el mismo `ForecastResponse` del `POST`, pero con `cells`: cada hora trae `cells` en lugar de `grid` y la raíz no trae `grid`. Recortado a la primera de las 9 horas y al primer mapa:

<!-- schema: ForecastResponse capture: forecast_get_cells -->
```json
{
  "forecast_id": "8e664f93-f11f-4fe2-8534-8370d25142d1",
  "created_at": "2026-12-05T21:29:07.675003Z",
  "model": {"name": "jadnet-v10b", "version": "2026.12.05"},
  "client_reference": "example-2024-07-10",
  "input": {"start_time": "2024-07-09T12:00:00Z", "end_time": "2024-07-11T12:00:00Z", "hours": 49},
  "latency_ms": 7094.3,
  "units": {"rh": "%", "t": "K", "u": "m/s", "v": "m/s"},
  "warnings": [],
  "forecasts": [
    {
      "valid_time": "2024-07-10T00:00:00Z",
      "summary": {
        "rh": {"min": 25.237, "mean": 68.245, "max": 100.0},
        "t": {"min": 277.053, "mean": 282.539, "max": 291.142},
        "u": {"min": -3.349, "mean": -0.003, "max": 2.024},
        "v": {"min": -2.741, "mean": 0.092, "max": 4.391}
      },
      "cells": [
        {"row": 10, "col": 5, "lat": -9.99448, "lon": -77.89632, "elevation_m": 731.1, "rh": 72.895, "t": 290.397, "u": 1.321, "v": 0.482},
        {"row": 35, "col": 17, "lat": -9.32016, "lon": -77.5683, "elevation_m": 3080.9, "rh": 64.576, "t": 279.097, "u": 1.473, "v": 0.61}
      ]
    },
    "… 8 horas más, con las mismas dos celdas"
  ],
  "links": {
    "self": "http://localhost:8000/v1/forecasts/8e664f93-f11f-4fe2-8534-8370d25142d1",
    "maps": [
      {"valid_time": "2024-07-10T00:00:00Z", "rh": "http://localhost:8000/v1/forecasts/8e664f93-f11f-4fe2-8534-8370d25142d1/maps/rh.png?valid_time=2024-07-10T00%3A00%3A00Z", "t": "http://localhost:8000/v1/forecasts/8e664f93-f11f-4fe2-8534-8370d25142d1/maps/t.png?valid_time=2024-07-10T00%3A00%3A00Z", "wind": "http://localhost:8000/v1/forecasts/8e664f93-f11f-4fe2-8534-8370d25142d1/maps/wind.png?valid_time=2024-07-10T00%3A00%3A00Z"},
      "… una entrada por hora"
    ],
    "point": "http://localhost:8000/v1/forecasts/8e664f93-f11f-4fe2-8534-8370d25142d1/point?lat={lat}&lon={lon}",
    "alerts": "http://localhost:8000/v1/forecasts/8e664f93-f11f-4fe2-8534-8370d25142d1/alerts",
    "recommendations": "http://localhost:8000/v1/forecasts/8e664f93-f11f-4fe2-8534-8370d25142d1/recommendations?activity={activity}&lat={lat}&lon={lon}",
    "activities": "http://localhost:8000/v1/activities"
  }
}
```

Cabeceras reales del pronóstico de ejemplo (ya borrado):

```
cache-control: public, max-age=31536000, immutable
etag: "673fa89d5dbfa0b899c9eded2f660596"
```

El `ETag` depende de la URL completa, incluido el id: la misma consulta sobre otro pronóstico trae otro `ETag`. Si se reenvía el `ETag` de tu propia respuesta en `If-None-Match`, la respuesta es `304` sin body y con las mismas cabeceras. `links.self` va sin query string. Sin `cells`, el body es idéntico byte por byte al del `POST` de la sección 3.4 (comprobado: [forecast_get.response.json](examples/responses/forecast_get.response.json) es igual a [forecast_create.response.json](examples/responses/forecast_create.response.json)).

**Errores** (respuestas reales del contenedor):

| Código | Cuándo | Ejemplo real de `detail` |
|---|---|---|
| 422 | El id no es un UUID | `` {"message": "Invalid request", "errors": ["path.forecast_id: Input should be a valid UUID, invalid character: found `n` at 0"]} `` |
| 422 | `cells` mal escrito o fuera de la malla (`?cells=70:1,a:b`) | `{"message": "Invalid cells", "errors": ["'70:1' is outside the grid (rows 0-69, columns 0-34)", "'a:b' is not a row:col pair"]}` |
| 404 | El id no existe o ya se borró | `{"message": "Forecast 00000000-0000-0000-0000-000000000000 not found", "errors": []}` |
| 503 | El modelo no está cargado, la base no está configurada o no responde | `{"message": "The database is unavailable", "errors": []}` |

| Para quién | Qué busca | Ideas de uso |
|---|---|---|
| Frontend, agente y otros servicios | Reabrir un pronóstico sin volver a correr el modelo | Abrir un link compartido por su id; la caché del navegador evita volver a descargarlo. |
| Frontend web o app | Dibujar el mapa con colores propios | Pedir la malla completa en JSON (ver sección 5). |
| Apps móviles y bots de mensajería | Una respuesta liviana | Pedir solo las celdas que importan con `cells`. |

### 3.6 `DELETE /v1/forecasts/{id}`

**Qué hace:** borra el pronóstico y sus mapas (la tabla de mapas tiene `on delete cascade`). Después, todos los endpoints de ese id responden `404`. Las copias que ya estén en la caché de un navegador o de un proxy no se pueden recuperar ni invalidar desde el servicio.

**Campos**

| Campo | Dónde va | Tipo | Unidad | Significado | Mínimo | Máximo | Por defecto | Valores de ejemplo reales que funcionan |
|---|---|---|---|---|---|---|---|---|
| `id` | ruta, obligatorio | UUID | — | `forecast_id` del pronóstico a borrar | — | — | — (obligatorio) | el `forecast_id` de tu propio `POST` |

**Request**

```http
DELETE /v1/forecasts/{id}
```

**Response 204:** sin body (real: el pronóstico de la sección 3.4 se borró así). Después, `GET /v1/forecasts/{id}` responde `404` con este body real (el del pronóstico de ejemplo, `8e664f93-f11f-4fe2-8534-8370d25142d1`):

<!-- schema: ErrorResponse capture: forecast_get_deleted -->
```json
{
  "detail": {"message": "Forecast 8e664f93-f11f-4fe2-8534-8370d25142d1 not found", "errors": []}
}
```

**Errores** (respuestas reales del contenedor):

| Código | Cuándo | Ejemplo real de `detail` |
|---|---|---|
| 422 | El id no es un UUID | `` {"message": "Invalid request", "errors": ["path.forecast_id: Input should be a valid UUID, invalid character: found `n` at 0"]} `` |
| 404 | El id no existe, por ejemplo en un segundo `DELETE` del mismo id | `{"message": "Forecast 8e664f93-f11f-4fe2-8534-8370d25142d1 not found", "errors": []}` |
| 503 | La base no está configurada o no responde | `{"message": "The database is unavailable", "errors": []}` |

| Para quién | Qué busca | Ideas de uso |
|---|---|---|
| Operación y pruebas automáticas | No acumular pronósticos de prueba | Las pruebas funcionales borran cada pronóstico que crean al terminar. |
| Integradores | Retirar datos equivocados | Borrar un pronóstico generado con un GFS incorrecto y volver a hacer el `POST`. |

### 3.7 `GET /v1/forecasts/{id}/maps/{variable}.png`

**Qué hace:** dibuja una hora del pronóstico como imagen PNG de 506 × 836 px, sobre curvas de nivel del terreno cada 1000 m y con barra de colores. La imagen no se guarda: se genera al momento desde los mapas guardados.
- `rh`: humedad relativa, escala de azules de 0 a 100 %.
- `t`: temperatura en °C, escala azul/rojo centrada en 0 °C.
- `wind`: velocidad del viento (m/s) en escala de violetas, con flechas de dirección.

**Campos**

| Campo | Dónde va | Tipo | Unidad | Significado | Mínimo | Máximo | Por defecto | Valores de ejemplo reales que funcionan |
|---|---|---|---|---|---|---|---|---|
| `forecast_id` | ruta | UUID | — | Id que devolvió `POST /v1/forecasts` | — | — | obligatorio | el `forecast_id` de tu `POST` |
| `variable` | ruta | texto (enum) | — | Mapa a dibujar | — | — | obligatorio | `rh`, `t`, `wind` |
| `valid_time` | query | fecha-hora ISO 8601 | UTC | Hora del pronóstico a dibujar; debe ser una de sus `valid_time` (`forecasts[i].valid_time` o `links.maps[i].valid_time`). Sin zona horaria se lee como UTC | primera hora del pronóstico | última hora del pronóstico | la primera hora | `2024-07-10T12:00:00Z`, `2024-07-10T00:00:00Z`, `2024-07-11T00:00:00Z`; también se aceptan `2024-07-10T12:00:00`, `2024-07-10T07:00:00-05:00`, `2024-07-10T12:00Z`, `2024-07-10 12:00` y `2024-07-10` (= 00 UTC) |

Lo más simple es usar las URLs de `links.maps` de la respuesta del `POST`, que ya traen `valid_time` codificado.

**Request**

```http
GET /v1/forecasts/{id}/maps/t.png?valid_time=2024-07-10T12:00:00Z
```

**Response 200:** `content-type: image/png`, sin JSON. Cabeceras reales del pronóstico de ejemplo (ya borrado; el `ETag` de tu pronóstico será otro):

```http
HTTP/1.1 200 OK
cache-control: public, max-age=31536000, immutable
etag: "b558a52ec1ab5ae2ded907fc4ff208a9"
content-length: 136229
content-type: image/png
```

Tamaños reales a las 12 UTC ([map_rh](examples/responses/map_rh.response.json), [map_t](examples/responses/map_t.response.json), [map_wind](examples/responses/map_wind.response.json)): 131 325 bytes (`rh`), 136 229 (`t`) y 162 110 (`wind`). Sin `valid_time` se dibuja la primera hora del pronóstico (`2024-07-10T00:00:00Z` en el ejemplo). Si se reenvía el `ETag` de tu propia respuesta en `If-None-Match`, la respuesta es `304` sin body.

| RH, 2024-07-10 12 UTC | T, 2024-07-10 12 UTC | Viento, 2024-07-10 12 UTC |
|---|---|---|
| ![RH](examples/responses/map_rh.png) | ![T](examples/responses/map_t.png) | ![Viento](examples/responses/map_wind.png) |

**Errores** (además de los comunes: id inválido, 404 y 503):

| Código | Cuándo | Body real |
|---|---|---|
| 422 | Variable desconocida (`x.png`) | `{"detail": {"message": "Invalid request", "errors": ["path.variable: Input should be 'rh', 't' or 'wind'"]}}` |
| 422 | `valid_time` que no es fecha (`abc`) | `{"detail": {"message": "Invalid request", "errors": ["query.valid_time: Input should be a valid datetime or date, input is too short"]}}` |
| 422 | Hora que no está en el pronóstico (`2024-07-12T06:00:00Z`) | `{"detail": {"message": "The forecast has no valid_time 2024-07-12T06:00:00+00:00", "errors": ["Available: 2024-07-10T00:00:00+00:00, 2024-07-10T03:00:00+00:00, 2024-07-10T06:00:00+00:00, 2024-07-10T09:00:00+00:00, 2024-07-10T12:00:00+00:00, 2024-07-10T15:00:00+00:00, 2024-07-10T18:00:00+00:00, 2024-07-10T21:00:00+00:00, 2024-07-11T00:00:00+00:00"]}}` |

| Para quién | Qué busca | Ideas de uso |
|---|---|---|
| Frontend web o app | Una imagen lista para un `<img src>`, sin procesar 2450 números por variable | Carrusel de las 9 horas con las URLs de `links.maps` |
| Municipios, gobiernos regionales | Insertar el mapa de helada o de viento en un boletín | `t.png` de las 12 UTC (07:00 de Lima), la hora más fría del ejemplo |
| Medios, radios locales, redes sociales | Una imagen clara del pronóstico del día | Publicar `wind.png` de la tarde |
| Cooperativas, asociaciones de productores | Enviar el mapa por WhatsApp o Telegram | Descargar el PNG y reenviarlo |

### 3.8 `GET /v1/forecasts/{id}/point`

**Qué hace:** devuelve la serie del tiempo en el píxel WRF más cercano a una coordenada, una entrada por cada hora del pronóstico. Para cada hora trae T en K y °C, humedad relativa, punto de rocío, velocidad y dirección meteorológica del viento (de dónde sopla, en grados desde el norte en sentido horario), y las componentes U y V.

**Campos**

| Campo | Dónde va | Tipo | Unidad | Significado | Mínimo | Máximo | Por defecto | Valores de ejemplo reales que funcionan |
|---|---|---|---|---|---|---|---|---|
| `forecast_id` | ruta | UUID | — | Id que devolvió `POST /v1/forecasts` | — | — | obligatorio | el `forecast_id` de tu `POST` |
| `lat` | query | número | grados (negativo = sur) | Latitud del sitio; se usa el píxel más cercano | -10.2776 | -8.3897 | obligatorio | `-9.527` (Huaraz), `-9.122` (Huascarán Sur), `-9.920` (Pastoruri) |
| `lon` | query | número | grados (negativo = oeste) | Longitud del sitio | -78.0466 | -77.0900 | obligatorio | `-77.528` (Huaraz), `-77.604` (Huascarán Sur), `-77.180` (Pastoruri) |

Campos de la respuesta:

| Campo | Dónde va | Tipo | Unidad | Significado | Valores de ejemplo reales |
|---|---|---|---|---|---|
| `forecast_id` | body | UUID | — | El pronóstico consultado | `"8e664f93-f11f-4fe2-8534-8370d25142d1"` |
| `model.name`, `model.version` | body | texto | — | Modelo que lo generó | `"jadnet-v10b"`, `"2026.12.05"` |
| `location.requested_lat`, `requested_lon` | body | número | grados | La coordenada pedida, tal cual | `-9.53`, `-77.53` |
| `location.row`, `location.col` | body | entero | — | Píxel elegido: fila 0–69 (0 = sur), columna 0–34 (0 = oeste) | `27`, `18` |
| `location.lat`, `location.lon` | body | número | grados | Centro de ese píxel | `-9.53594`, `-77.54096` |
| `location.elevation_m` | body | número | m | Altura media del terreno del píxel (115.3 a 5781.8 m) | `3187.2` |
| `location.distance_km` | body | número | km | Distancia de la coordenada pedida al centro del píxel (hasta unos 2.1 km en las esquinas) | `1.371` |
| `series[i].valid_time` | body, una entrada por hora | fecha-hora | UTC | Hora del pronóstico | `"2024-07-10T00:00:00Z"` |
| `series[i].t_k`, `t_c` | body, una entrada por hora | número | K, °C | Temperatura a 2 m | `279.4`, `6.25` |
| `series[i].rh` | body, una entrada por hora | número | % | Humedad relativa a 2 m | `73.2` |
| `series[i].dew_point_c` | body, una entrada por hora | número | °C | Punto de rocío | `1.8` |
| `series[i].wind_speed_ms` | body, una entrada por hora | número | m/s | Velocidad del viento a 10 m | `1.9` |
| `series[i].wind_direction_deg` | body, una entrada por hora | número | grados | De dónde sopla el viento, desde el norte en sentido horario (270 = del oeste) | `239.5` |
| `series[i].u`, `series[i].v` | body, una entrada por hora | número | m/s | Componentes oeste→este y sur→norte | `1.63`, `0.96` |

**Request**

```http
GET /v1/forecasts/{id}/point?lat=-9.53&lon=-77.53
```

**Response 200** (completa, las 9 horas):

<!-- schema: PointResponse capture: point -->
```json
{
  "forecast_id": "8e664f93-f11f-4fe2-8534-8370d25142d1",
  "model": {"name": "jadnet-v10b", "version": "2026.12.05"},
  "location": {"requested_lat": -9.53, "requested_lon": -77.53, "row": 27, "col": 18, "lat": -9.53594, "lon": -77.54096, "elevation_m": 3187.2, "distance_km": 1.371},
  "series": [
    {"valid_time": "2024-07-10T00:00:00Z", "t_k": 279.4, "t_c": 6.25, "rh": 73.2, "dew_point_c": 1.8, "wind_speed_ms": 1.9, "wind_direction_deg": 239.5, "u": 1.63, "v": 0.96},
    {"valid_time": "2024-07-10T03:00:00Z", "t_k": 283.61, "t_c": 10.46, "rh": 51.0, "dew_point_c": 0.75, "wind_speed_ms": 10.42, "wind_direction_deg": 264.1, "u": 10.36, "v": 1.08},
    {"valid_time": "2024-07-10T06:00:00Z", "t_k": 282.94, "t_c": 9.79, "rh": 50.4, "dew_point_c": -0.03, "wind_speed_ms": 8.97, "wind_direction_deg": 261.9, "u": 8.88, "v": 1.26},
    {"valid_time": "2024-07-10T09:00:00Z", "t_k": 282.07, "t_c": 8.92, "rh": 42.9, "dew_point_c": -3.02, "wind_speed_ms": 7.66, "wind_direction_deg": 258.9, "u": 7.52, "v": 1.48},
    {"valid_time": "2024-07-10T12:00:00Z", "t_k": 281.77, "t_c": 8.62, "rh": 47.0, "dew_point_c": -2.07, "wind_speed_ms": 5.47, "wind_direction_deg": 254.5, "u": 5.27, "v": 1.46},
    {"valid_time": "2024-07-10T15:00:00Z", "t_k": 287.19, "t_c": 14.04, "rh": 40.0, "dew_point_c": 0.64, "wind_speed_ms": 6.74, "wind_direction_deg": 260.4, "u": 6.65, "v": 1.13},
    {"valid_time": "2024-07-10T18:00:00Z", "t_k": 290.47, "t_c": 17.32, "rh": 33.6, "dew_point_c": 1.14, "wind_speed_ms": 6.63, "wind_direction_deg": 285.4, "u": 6.39, "v": -1.76},
    {"valid_time": "2024-07-10T21:00:00Z", "t_k": 289.04, "t_c": 15.89, "rh": 37.0, "dew_point_c": 1.19, "wind_speed_ms": 7.52, "wind_direction_deg": 300.6, "u": 6.48, "v": -3.83},
    {"valid_time": "2024-07-11T00:00:00Z", "t_k": 279.74, "t_c": 6.59, "rh": 68.7, "dew_point_c": 1.25, "wind_speed_ms": 0.54, "wind_direction_deg": 287.3, "u": 0.52, "v": -0.16}
  ]
}
```

Mismas cabeceras de caché (`Cache-Control: public, max-age=31536000, immutable`, `ETag`) y `304` con `If-None-Match`.

**Errores** (además de los comunes):

| Código | Cuándo | Body real |
|---|---|---|
| 422 | Coordenada fuera del dominio (`lat=-12.05&lon=-77.04`, Lima) | `{"detail": {"message": "Invalid request", "errors": ["query.lat: Input should be greater than or equal to -10.2776", "query.lon: Input should be less than or equal to -77.09"]}}` |
| 422 | Falta un parámetro (`?lat=-9.53`) | `{"detail": {"message": "Invalid request", "errors": ["query.lon: Field required"]}}` |
| 422 | Valor que no es número (`lat=abc`) | `{"detail": {"message": "Invalid request", "errors": ["query.lat: Input should be a valid number, unable to parse string as a number"]}}` |

| Para quién | Qué busca | Ideas de uso |
|---|---|---|
| Agricultores, juntas de usuarios de riego | La mínima de la noche y la humedad en su parcela | Decidir el riego nocturno con `t_c` de las 09–12 UTC |
| Mineras | Viento y temperatura en el tajo o en la relavera | Planificar voladuras, transporte y control de polvo |
| Centrales hidroeléctricas | Temperatura y humedad en la cuenca alta | Seguir el deshielo y la nubosidad |
| Refugios de montaña, guías | Temperatura, punto de rocío y viento en el refugio | Serie del píxel de Laguna 69 o de Pastoruri |
| Constructoras | Condiciones en la obra hora por hora | Elegir la hora del vaciado de concreto |

### 3.9 `GET /v1/forecasts/{id}/alerts`

**Qué hace:** para cada hora mide qué parte del dominio supera tres umbrales: helada (`T < frost_c`), viento fuerte (`velocidad > wind_ms`) y aire muy seco (`RH < dry_rh`). Devuelve el área afectada, el número de píxeles, el píxel más extremo y un nivel.
- **Nivel por hora:** se toma el `area_pct` más alto de las tres amenazas. `none` si no hay píxeles, `low` si es menos del 10 %, `moderate` del 10 % a menos del 30 %, `high` si es 30 % o más.
- **`overall_level`:** el nivel más alto de todas las horas.
- **`max_elevation_m`:** limita el análisis a las zonas bajas (por ejemplo, cultivos por debajo de 4000 m) para que los glaciares no disparen la alerta de helada.
- **Fórmulas y código:** [sección 4.2](#42-alertas-get-alerts).

**Campos**

| Campo | Dónde va | Tipo | Unidad | Significado | Mínimo | Máximo | Por defecto | Valores de ejemplo reales que funcionan |
|---|---|---|---|---|---|---|---|---|
| `forecast_id` | ruta | UUID | — | Id que devolvió `POST /v1/forecasts` | — | — | obligatorio | el `forecast_id` de tu `POST` |
| `frost_c` | query | número | °C | Hay helada donde T < `frost_c` | -30 | 15 | 0 | `0` (helada), `2` (también cuenta el riesgo de helada) |
| `wind_ms` | query | número | m/s | Hay viento fuerte donde la velocidad > `wind_ms` | 0 | 60 | 12 | `12`, `8` (límite tolerado de `drone_flight`) |
| `dry_rh` | query | número | % | Hay aire muy seco donde RH < `dry_rh` | 0 | 100 | 20 | `20`, `40` |
| `max_elevation_m` | query | número | m | Solo cuenta los píxeles con terreno a esa altura o por debajo | 115.3 (el píxel más bajo) | sin máximo; desde 5781.8 m cuenta todos | vacío = todos los píxeles | `4000` (valles y cultivos), `3000` |

Los límites son inclusivos. Con `wind_ms=0` todo píxel con algo de viento cuenta como viento fuerte (en el ejemplo, el 100 % en las 9 horas) y con `dry_rh=0` nunca hay aire seco: son válidos pero poco útiles.

Campos de la respuesta:

| Campo | Dónde va | Tipo | Unidad | Significado | Valores de ejemplo reales |
|---|---|---|---|---|---|
| `forecast_id`, `model` | body | UUID, objeto | — | Como en `point` | `"8e664f93-f11f-4fe2-8534-8370d25142d1"`, `{"name": "jadnet-v10b", "version": "2026.12.05"}` |
| `thresholds` | body | objeto | °C, m/s, %, m | Los cuatro umbrales usados (`max_elevation_m` es `null` si no se envió) | `{"frost_c": 0.0, "wind_ms": 12.0, "dry_rh": 20.0, "max_elevation_m": null}` |
| `pixels_considered` | body | entero | píxeles | Píxeles analizados: 2450, o los que están bajo `max_elevation_m` | `2450`; `1447` con `max_elevation_m=4000` |
| `rules` | body | texto | — | Las reglas de arriba, en inglés | `"Each hazard counts the considered pixels beyond its threshold: …"` |
| `overall_level` | body | `none`/`low`/`moderate`/`high` | — | El nivel más alto de todas las horas | `"moderate"`; `"low"` con `max_elevation_m=4000` |
| `times[i].valid_time` | body, una entrada por hora | fecha-hora | UTC | Hora | `"2024-07-10T09:00:00Z"` |
| `times[i].level` | body, una entrada por hora | `none`/`low`/`moderate`/`high` | — | Nivel de esa hora | `"moderate"` |
| `times[i].frost`, `strong_wind`, `dry_air` | body, una entrada por hora | objeto | — | Una entrada por amenaza, con `pixels`, `area_pct` y `worst` | ver las tres filas siguientes |
| `….pixels` | dentro de cada amenaza | entero | píxeles | Píxeles que superan el umbral | `246` (helada a las 09 UTC) |
| `….area_pct` | dentro de cada amenaza | número | % | `pixels` sobre `pixels_considered` | `10.04` (246 de 2450) |
| `….worst` | dentro de cada amenaza | objeto o `null` | grados, m, °C / m/s / % | El píxel más extremo (`row`, `col`, `lat`, `lon`, `elevation_m`, `value`, `unit`): el más frío, el de más viento o el más seco. `null` si ningún píxel supera el umbral | `{"row": 44, "col": 20, "lat": -9.07741, "lon": -77.4863, "elevation_m": 4998.0, "value": -7.76, "unit": "°C"}`; `null` |

**Request**

```http
GET /v1/forecasts/{id}/alerts
```

**Response 200** (completa, con los valores por defecto `frost_c=0`, `wind_ms=12`, `dry_rh=20` y sin `max_elevation_m`):

<!-- schema: AlertsResponse capture: alerts -->
```json
{
  "forecast_id": "8e664f93-f11f-4fe2-8534-8370d25142d1",
  "model": {"name": "jadnet-v10b", "version": "2026.12.05"},
  "thresholds": {"frost_c": 0.0, "wind_ms": 12.0, "dry_rh": 20.0, "max_elevation_m": null},
  "pixels_considered": 2450,
  "rules": "Each hazard counts the considered pixels beyond its threshold: frost T < frost_c, strong wind speed > wind_ms, very dry air RH < dry_rh. area_pct is that count over the considered pixels (all 2450, or those at or below max_elevation_m). The level of an hour comes from its largest area_pct: none = no pixel, low = under 10 %, moderate = 10 % to under 30 %, high = 30 % or more. overall_level is the highest level of all hours.",
  "overall_level": "moderate",
  "times": [
    {
      "valid_time": "2024-07-10T00:00:00Z",
      "level": "none",
      "frost": {"pixels": 0, "area_pct": 0.0, "worst": null},
      "strong_wind": {"pixels": 0, "area_pct": 0.0, "worst": null},
      "dry_air": {"pixels": 0, "area_pct": 0.0, "worst": null}
    },
    {
      "valid_time": "2024-07-10T03:00:00Z",
      "level": "low",
      "frost": {"pixels": 96, "area_pct": 3.92, "worst": {"row": 33, "col": 26, "lat": -9.37411, "lon": -77.32228, "elevation_m": 5480.9, "value": -5.71, "unit": "°C"}},
      "strong_wind": {"pixels": 0, "area_pct": 0.0, "worst": null},
      "dry_air": {"pixels": 0, "area_pct": 0.0, "worst": null}
    },
    {
      "valid_time": "2024-07-10T06:00:00Z",
      "level": "low",
      "frost": {"pixels": 143, "area_pct": 5.84, "worst": {"row": 44, "col": 20, "lat": -9.07741, "lon": -77.4863, "elevation_m": 4998.0, "value": -6.71, "unit": "°C"}},
      "strong_wind": {"pixels": 10, "area_pct": 0.41, "worst": {"row": 15, "col": 8, "lat": -9.85961, "lon": -77.81432, "elevation_m": 2600.4, "value": 14.01, "unit": "m/s"}},
      "dry_air": {"pixels": 0, "area_pct": 0.0, "worst": null}
    },
    {
      "valid_time": "2024-07-10T09:00:00Z",
      "level": "moderate",
      "frost": {"pixels": 246, "area_pct": 10.04, "worst": {"row": 44, "col": 20, "lat": -9.07741, "lon": -77.4863, "elevation_m": 4998.0, "value": -7.76, "unit": "°C"}},
      "strong_wind": {"pixels": 17, "area_pct": 0.69, "worst": {"row": 15, "col": 8, "lat": -9.85961, "lon": -77.81432, "elevation_m": 2600.4, "value": 16.01, "unit": "m/s"}},
      "dry_air": {"pixels": 0, "area_pct": 0.0, "worst": null}
    },
    {
      "valid_time": "2024-07-10T12:00:00Z",
      "level": "low",
      "frost": {"pixels": 172, "area_pct": 7.02, "worst": {"row": 44, "col": 20, "lat": -9.07741, "lon": -77.4863, "elevation_m": 4998.0, "value": -7.66, "unit": "°C"}},
      "strong_wind": {"pixels": 17, "area_pct": 0.69, "worst": {"row": 15, "col": 9, "lat": -9.85961, "lon": -77.78698, "elevation_m": 2639.8, "value": 15.72, "unit": "m/s"}},
      "dry_air": {"pixels": 0, "area_pct": 0.0, "worst": null}
    },
    {
      "valid_time": "2024-07-10T15:00:00Z",
      "level": "low",
      "frost": {"pixels": 18, "area_pct": 0.73, "worst": {"row": 43, "col": 16, "lat": -9.10438, "lon": -77.59563, "elevation_m": 5590.0, "value": -3.22, "unit": "°C"}},
      "strong_wind": {"pixels": 12, "area_pct": 0.49, "worst": {"row": 15, "col": 9, "lat": -9.85961, "lon": -77.78698, "elevation_m": 2639.8, "value": 15.03, "unit": "m/s"}},
      "dry_air": {"pixels": 0, "area_pct": 0.0, "worst": null}
    },
    {
      "valid_time": "2024-07-10T18:00:00Z",
      "level": "low",
      "frost": {"pixels": 6, "area_pct": 0.24, "worst": {"row": 43, "col": 16, "lat": -9.10438, "lon": -77.59563, "elevation_m": 5590.0, "value": -2.58, "unit": "°C"}},
      "strong_wind": {"pixels": 5, "area_pct": 0.2, "worst": {"row": 15, "col": 9, "lat": -9.85961, "lon": -77.78698, "elevation_m": 2639.8, "value": 13.88, "unit": "m/s"}},
      "dry_air": {"pixels": 0, "area_pct": 0.0, "worst": null}
    },
    {
      "valid_time": "2024-07-10T21:00:00Z",
      "level": "low",
      "frost": {"pixels": 6, "area_pct": 0.24, "worst": {"row": 43, "col": 16, "lat": -9.10438, "lon": -77.59563, "elevation_m": 5590.0, "value": -2.22, "unit": "°C"}},
      "strong_wind": {"pixels": 4, "area_pct": 0.16, "worst": {"row": 15, "col": 8, "lat": -9.85961, "lon": -77.81432, "elevation_m": 2600.4, "value": 13.62, "unit": "m/s"}},
      "dry_air": {"pixels": 0, "area_pct": 0.0, "worst": null}
    },
    {
      "valid_time": "2024-07-11T00:00:00Z",
      "level": "none",
      "frost": {"pixels": 0, "area_pct": 0.0, "worst": null},
      "strong_wind": {"pixels": 0, "area_pct": 0.0, "worst": null},
      "dry_air": {"pixels": 0, "area_pct": 0.0, "worst": null}
    }
  ]
}
```

Con `max_elevation_m=4000`, el mismo pronóstico considera 1447 píxeles y su `overall_level` baja de `moderate` a `low` (niveles por hora: `none, none, low, low, low, low, low, low, none`; respuesta completa en [alerts_below_4000m.response.json](examples/responses/alerts_below_4000m.response.json)). Con `max_elevation_m=115.3` queda un solo píxel. Mismas cabeceras de caché y `304`.

**Errores** (además de los comunes):

| Código | Cuándo | Body real |
|---|---|---|
| 422 | `max_elevation_m` por debajo del píxel más bajo (`100`) | `{"detail": {"message": "Invalid request", "errors": ["query.max_elevation_m: Input should be greater than or equal to 115.3"]}}` |
| 422 | Umbral fuera de rango (`frost_c=20`) | `{"detail": {"message": "Invalid request", "errors": ["query.frost_c: Input should be less than or equal to 15"]}}` |
| 422 | `wind_ms=-1` | `{"detail": {"message": "Invalid request", "errors": ["query.wind_ms: Input should be greater than or equal to 0"]}}` |
| 422 | `dry_rh=101` | `{"detail": {"message": "Invalid request", "errors": ["query.dry_rh: Input should be less than or equal to 100"]}}` |

| Para quién | Qué busca | Ideas de uso |
|---|---|---|
| Defensa civil, gobiernos regionales y locales | Qué parte del territorio tendrá helada y a qué hora | Aviso a la población cuando `overall_level` es `moderate` o `high` |
| Agricultores, agencias agrarias | Helada solo en las zonas de cultivo | `max_elevation_m=4000` y `frost_c=2` para decidir si riegan o cubren |
| Agencias de turismo, policía de alta montaña | Viento fuerte en rutas y zonas altas | `strong_wind.worst` indica dónde y cuánto |
| Bomberos forestales, juntas de riego | Aire muy seco que favorece incendios o evaporación | `dry_rh=40` en la temporada seca |

### 3.10 `GET /v1/forecasts/{id}/recommendations`

**Qué hace:** para el píxel más cercano a un sitio y una actividad, califica cada hora con un puntaje de 0 a 1 y un estado (`good`, `fair` o `poor`), con una razón por regla. Agrupa las horas buenas seguidas en las mejores ventanas (en UTC y en hora de Lima), lista las horas que conviene evitar y da un resumen en español. Son **heurísticas basadas en reglas** aplicadas al pronóstico, no un modelo entrenado.
- **Puntaje:** una regla vale 1 si el valor está en su rango ideal, 0.5 si solo está en el tolerado y 0 si está fuera (límites inclusivos). Una hora vale 0 si falla alguna regla; si no, el promedio de sus reglas. Es `good` si todas las reglas son ideales, `fair` si todas son al menos toleradas y `poor` si alguna falla.
- **Mejores ventanas:** se unen las horas `good` seguidas (cada 3 h); si no hay ninguna, las `fair`. Primero las de más horas, después las de mayor puntaje y después las más tempranas.
- **`frost_protection`** además devuelve `act_before`: la primera hora con helada (T < 0 °C) o, si no hay helada, con riesgo de helada (T < 2 °C). En las demás actividades viene en `null`.
- **Sensación térmica:** fórmula de Environment Canada / NWS cuando T ≤ 10 °C y el viento es ≥ 4.8 km/h; si no, es igual a T.
- **Fórmulas, tablas de reglas con su código y dos ejemplos paso a paso:** [sección 4.4](#44-recomendaciones-get-recommendations).

**Campos**

| Campo | Dónde va | Tipo | Unidad | Significado | Mínimo | Máximo | Por defecto | Valores de ejemplo reales que funcionan |
|---|---|---|---|---|---|---|---|---|
| `forecast_id` | ruta | UUID | — | Id que devolvió `POST /v1/forecasts` | — | — | obligatorio | el `forecast_id` de tu `POST` |
| `activity` | query | texto (enum) | — | Actividad a planificar | — | — | obligatorio | `spraying`, `frost_protection`, `mountaineering`, `drone_flight`, `crop_drying`, `outdoor_works` |
| `lat` | query | número | grados (negativo = sur) | Latitud del sitio | -10.2776 | -8.3897 | obligatorio | `-9.86` (sitio a 4371.5 m), `-9.122` (Huascarán Sur), `-9.048` (Caraz) |
| `lon` | query | número | grados (negativo = oeste) | Longitud del sitio | -78.0466 | -77.0900 | obligatorio | `-77.514`, `-77.604`, `-77.810` |

**Las 6 actividades y sus reglas** (copiadas de `GET /v1/activities`; límites inclusivos):

| `activity` | Nombre | Para quién | Qué busca | Reglas |
|---|---|---|---|---|
| `spraying` | Fumigación y aplicación de agroquímicos | Agricultores, cooperativas y técnicos agrícolas | Viento suave sin calma (evita deriva e inversión), temperatura templada, humedad media y sin helada | viento (`wind_speed_ms`): ideal 1 a 4 m/s; tolerado 1 a 5 m/s · temperatura (`t_c`): ideal 10 a 25 °C; tolerado 8 a 28 °C · humedad (`rh`): ideal 50 a 80 %; tolerado 40 a 85 % · sin helada (`t_c`): ideal ≥ 0 °C; tolerado ≥ 0 °C |
| `frost_protection` | Protección de cultivos y ganado ante heladas | Agricultores, ganaderos de altura y gobiernos locales | Horas con riesgo de helada (T < 2 °C) y helada (T < 0 °C); hay que actuar antes de la primera | sin riesgo de helada (`t_c`): ideal ≥ 2 °C; tolerado ≥ 0 °C |
| `mountaineering` | Ascenso y trekking de alta montaña | Guías, andinistas, agencias de turismo y rescatistas | Viento moderado y sensación térmica soportable | viento (`wind_speed_ms`): ideal ≤ 6 m/s; tolerado ≤ 10 m/s · sensación térmica (`wind_chill_c`): ideal ≥ -10 °C; tolerado ≥ -15 °C |
| `drone_flight` | Vuelos de dron | Operadores de minería, obras, topografía y agricultura de precisión | Viento por debajo del límite del equipo, sin frío extremo y aire no saturado | viento (`wind_speed_ms`): ideal ≤ 5 m/s; tolerado ≤ 8 m/s · temperatura (`t_c`): ideal ≥ 0 °C; tolerado ≥ -10 °C · humedad (`rh`): ideal ≤ 80 %; tolerado ≤ 90 % |
| `crop_drying` | Secado al aire libre de granos y cosechas | Productores de maíz, quinua, papa (chuño) y café | Aire seco, temperatura templada y algo de viento que renueve el aire | humedad (`rh`): ideal ≤ 40 %; tolerado ≤ 50 % · temperatura (`t_c`): ideal ≥ 15 °C; tolerado ≥ 10 °C · viento (`wind_speed_ms`): ideal 2 a 5 m/s; tolerado 1 a 6 m/s |
| `outdoor_works` | Obras y vaciado de concreto | Constructoras, municipios y residentes de obra | Temperatura de fraguado adecuada, viento moderado y sin helada | temperatura (`t_c`): ideal 10 a 25 °C; tolerado 5 a 30 °C · viento (`wind_speed_ms`): ideal ≤ 6 m/s; tolerado ≤ 10 m/s · sin helada (`t_c`): ideal ≥ 0 °C; tolerado ≥ 0 °C |

Campos de la respuesta:

| Campo | Dónde va | Tipo | Unidad | Significado | Valores de ejemplo reales |
|---|---|---|---|---|---|
| `forecast_id`, `model` | body | UUID, objeto | — | Como en `point` | `"8e664f93-f11f-4fe2-8534-8370d25142d1"`, `{"name": "jadnet-v10b", "version": "2026.12.05"}` |
| `activity.id`, `activity.name` | body | texto | — | La actividad pedida y su nombre en español | `"frost_protection"`, `"Protección de cultivos y ganado ante heladas"` |
| `method` | body | texto | — | Cómo se aplican las reglas, en inglés | `"Rule-based heuristic on the model forecast at the nearest WRF pixel, not a trained model. …"` |
| `location` | body | objeto | grados, m, km | El píxel usado, igual que en `point` | `{"requested_lat": -9.86, "requested_lon": -77.514, "row": 15, "col": 19, "lat": -9.85961, "lon": -77.51363, "elevation_m": 4371.5, "distance_km": 0.059}` |
| `summary` | body | texto | — | Una frase en español con la conclusión | `"Helada prevista desde el 10/07 a las 04:00 hora de Lima (mínima -0.7 °C, …)"` |
| `act_before`, `act_before_local` | body | fecha-hora o `null` | UTC / Lima | Solo `frost_protection`: primera hora con helada o, si no hay, con riesgo de helada; `null` en las demás actividades | `"2024-07-10T09:00:00Z"`, `"2024-07-10T04:00:00-05:00"` |
| `best_windows[i]` | body, lista | objeto | UTC / Lima, horas, 0 a 1 | Ventana de horas seguidas: `start`, `end` (UTC), `start_local`, `end_local` (Lima), `slots` (número de horas del pronóstico), `quality` (`good` o `fair`) y `score` (puntaje medio) | `{"start": "2024-07-10T15:00:00Z", "end": "2024-07-11T00:00:00Z", "start_local": "2024-07-10T10:00:00-05:00", "end_local": "2024-07-10T19:00:00-05:00", "slots": 4, "quality": "good", "score": 1.0}` |
| `avoid[i]` | body, lista | objeto | UTC / Lima | Hora `poor`: `valid_time`, `local_time` y las reglas que fallan en `reasons` | `{"valid_time": "2024-07-10T09:00:00Z", "local_time": "2024-07-10T04:00:00-05:00", "reasons": ["helada -0.7 °C ✗"]}` |
| `times[i].valid_time`, `local_time` | body, una entrada por hora | fecha-hora | UTC / Lima | Hora | `"2024-07-10T03:00:00Z"`, `"2024-07-09T22:00:00-05:00"` |
| `times[i].score` | body, una entrada por hora | número | 0 a 1 | Puntaje de la hora | `0.5` |
| `times[i].status` | body, una entrada por hora | `good`/`fair`/`poor` | — | Estado de la hora | `"fair"` |
| `times[i].conditions` | body, una entrada por hora | objeto | °C, %, m/s, °C | `t_c`, `rh`, `wind_speed_ms` y `wind_chill_c` del píxel | `{"t_c": 1.21, "rh": 84.6, "wind_speed_ms": 2.05, "wind_chill_c": -1.12}` |
| `times[i].reasons` | body, una entrada por hora | lista de texto | — | Una línea por regla: etiqueta, valor, unidad y ✓ ideal / ~ tolerado / ✗ falla | `["riesgo de helada 1.2 °C ~"]` |

**Request**

```http
GET /v1/forecasts/{id}/recommendations?activity=frost_protection&lat=-9.86&lon=-77.514
```

**Response 200** (completa; un sitio a 4371.5 m):

<!-- schema: RecommendationsResponse capture: recommendations_frost_protection_frost_site -->
```json
{
  "forecast_id": "8e664f93-f11f-4fe2-8534-8370d25142d1",
  "model": {"name": "jadnet-v10b", "version": "2026.12.05"},
  "activity": {"id": "frost_protection", "name": "Protección de cultivos y ganado ante heladas"},
  "method": "Rule-based heuristic on the model forecast at the nearest WRF pixel, not a trained model. Each rule scores 1 inside its ideal range, 0.5 inside its tolerated range and 0 outside (inclusive bounds). An hour scores 0 if any rule fails, otherwise the mean of its rule scores; status good = every rule ideal, fair = every rule at least tolerated, poor = some rule fails. best_windows merges consecutive good hours (3 h apart), or fair hours when none is good, best first (most hours, then highest score, then earliest). Wind chill follows the Environment Canada / NWS formula (T <= 10 °C and wind >= 4.8 km/h, otherwise it equals T). Local time is America/Lima (UTC-5, no daylight saving).",
  "location": {"requested_lat": -9.86, "requested_lon": -77.514, "row": 15, "col": 19, "lat": -9.85961, "lon": -77.51363, "elevation_m": 4371.5, "distance_km": 0.059},
  "summary": "Helada prevista desde el 10/07 a las 04:00 hora de Lima (mínima -0.7 °C, con riesgo desde el 09/07 a las 22:00): proteja cultivos y ganado antes de esa hora.",
  "act_before": "2024-07-10T09:00:00Z",
  "act_before_local": "2024-07-10T04:00:00-05:00",
  "best_windows": [
    {"start": "2024-07-10T15:00:00Z", "end": "2024-07-11T00:00:00Z", "start_local": "2024-07-10T10:00:00-05:00", "end_local": "2024-07-10T19:00:00-05:00", "slots": 4, "quality": "good", "score": 1.0},
    {"start": "2024-07-10T00:00:00Z", "end": "2024-07-10T00:00:00Z", "start_local": "2024-07-09T19:00:00-05:00", "end_local": "2024-07-09T19:00:00-05:00", "slots": 1, "quality": "good", "score": 1.0}
  ],
  "avoid": [
    {"valid_time": "2024-07-10T09:00:00Z", "local_time": "2024-07-10T04:00:00-05:00", "reasons": ["helada -0.7 °C ✗"]},
    {"valid_time": "2024-07-10T12:00:00Z", "local_time": "2024-07-10T07:00:00-05:00", "reasons": ["helada -0.2 °C ✗"]}
  ],
  "times": [
    {
      "valid_time": "2024-07-10T00:00:00Z",
      "local_time": "2024-07-09T19:00:00-05:00",
      "score": 1.0,
      "status": "good",
      "conditions": {"t_c": 7.26, "rh": 74.4, "wind_speed_ms": 1.34, "wind_chill_c": 6.7},
      "reasons": ["sin riesgo de helada 7.3 °C ✓"]
    },
    {
      "valid_time": "2024-07-10T03:00:00Z",
      "local_time": "2024-07-09T22:00:00-05:00",
      "score": 0.5,
      "status": "fair",
      "conditions": {"t_c": 1.21, "rh": 84.6, "wind_speed_ms": 2.05, "wind_chill_c": -1.12},
      "reasons": ["riesgo de helada 1.2 °C ~"]
    },
    {
      "valid_time": "2024-07-10T06:00:00Z",
      "local_time": "2024-07-10T01:00:00-05:00",
      "score": 0.5,
      "status": "fair",
      "conditions": {"t_c": 0.11, "rh": 89.9, "wind_speed_ms": 2.29, "wind_chill_c": -2.69},
      "reasons": ["riesgo de helada 0.1 °C ~"]
    },
    {
      "valid_time": "2024-07-10T09:00:00Z",
      "local_time": "2024-07-10T04:00:00-05:00",
      "score": 0.0,
      "status": "poor",
      "conditions": {"t_c": -0.66, "rh": 86.8, "wind_speed_ms": 2.69, "wind_chill_c": -4.02},
      "reasons": ["helada -0.7 °C ✗"]
    },
    {
      "valid_time": "2024-07-10T12:00:00Z",
      "local_time": "2024-07-10T07:00:00-05:00",
      "score": 0.0,
      "status": "poor",
      "conditions": {"t_c": -0.24, "rh": 87.7, "wind_speed_ms": 2.16, "wind_chill_c": -2.95},
      "reasons": ["helada -0.2 °C ✗"]
    },
    {
      "valid_time": "2024-07-10T15:00:00Z",
      "local_time": "2024-07-10T10:00:00-05:00",
      "score": 1.0,
      "status": "good",
      "conditions": {"t_c": 4.14, "rh": 63.2, "wind_speed_ms": 2.66, "wind_chill_c": 1.72},
      "reasons": ["sin riesgo de helada 4.1 °C ✓"]
    },
    {
      "valid_time": "2024-07-10T18:00:00Z",
      "local_time": "2024-07-10T13:00:00-05:00",
      "score": 1.0,
      "status": "good",
      "conditions": {"t_c": 6.43, "rh": 50.8, "wind_speed_ms": 4.31, "wind_chill_c": 3.44},
      "reasons": ["sin riesgo de helada 6.4 °C ✓"]
    },
    {
      "valid_time": "2024-07-10T21:00:00Z",
      "local_time": "2024-07-10T16:00:00-05:00",
      "score": 1.0,
      "status": "good",
      "conditions": {"t_c": 5.27, "rh": 56.7, "wind_speed_ms": 3.63, "wind_chill_c": 2.39},
      "reasons": ["sin riesgo de helada 5.3 °C ✓"]
    },
    {
      "valid_time": "2024-07-11T00:00:00Z",
      "local_time": "2024-07-10T19:00:00-05:00",
      "score": 1.0,
      "status": "good",
      "conditions": {"t_c": 6.1, "rh": 70.5, "wind_speed_ms": 1.22, "wind_chill_c": 6.1},
      "reasons": ["sin riesgo de helada 6.1 °C ✓"]
    }
  ]
}
```

Resúmenes reales del mismo pronóstico en otros sitios:

| `activity` | Sitio | `summary` |
|---|---|---|
| `spraying` | `lat=-9.53, lon=-77.53` (Huaraz, píxel a 3187.2 m) | Ningún horario pronosticado es apto para fumigar en este punto; el factor limitante más frecuente es: viento. |
| `frost_protection` | `lat=-9.53, lon=-77.53` (Huaraz, píxel a 3187.2 m) | Sin riesgo de helada en los 9 horarios pronosticados (mínima 6.3 °C). |
| `mountaineering` | `lat=-9.53, lon=-77.53` (Huaraz, píxel a 3187.2 m) | Mejor ventana para ascender o hacer trekking: el 09/07 a las 19:00 hora de Lima; 3 de los 9 horarios pronosticados tienen condiciones buenas. |
| `drone_flight` | `lat=-9.53, lon=-77.53` (Huaraz, píxel a 3187.2 m) | Mejor ventana para volar drones: el 09/07 a las 19:00 hora de Lima; 2 de los 9 horarios pronosticados tienen condiciones buenas. |
| `crop_drying` | `lat=-9.53, lon=-77.53` (Huaraz, píxel a 3187.2 m) | Ningún horario pronosticado es apto para secar granos al aire libre en este punto; el factor limitante más frecuente es: viento. |
| `outdoor_works` | `lat=-9.53, lon=-77.53` (Huaraz, píxel a 3187.2 m) | Ningún horario pronosticado es ideal para trabajar en obra o vaciar concreto; el más aceptable es el 10/07 de 01:00 a 19:00 hora de Lima. |
| `frost_protection` | `lat=-9.122, lon=-77.604` (Huascarán Sur, píxel a 5649.4 m) | Helada prevista desde el 09/07 a las 22:00 hora de Lima (mínima -4.2 °C): proteja cultivos y ganado antes de esa hora. |
| `mountaineering` | `lat=-9.122, lon=-77.604` (Huascarán Sur) | Mejor ventana para ascender o hacer trekking: del 09/07 19:00 al 10/07 19:00 hora de Lima; 9 de los 9 horarios pronosticados tienen condiciones buenas. |
| `spraying` | `lat=-9.048, lon=-77.810` (Caraz, píxel a 2292.8 m) | Ningún horario pronosticado es ideal para fumigar; el más aceptable es el 09/07 de 19:00 a 22:00 hora de Lima. |

Mismas cabeceras de caché y `304`.

**Errores** (además de los comunes):

| Código | Cuándo | Body real |
|---|---|---|
| 422 | Actividad desconocida (`activity=ski`) | `{"detail": {"message": "Invalid request", "errors": ["query.activity: Input should be 'spraying', 'frost_protection', 'mountaineering', 'drone_flight', 'crop_drying' or 'outdoor_works'"]}}` |
| 422 | Falta `activity` | `{"detail": {"message": "Invalid request", "errors": ["query.activity: Field required"]}}` |
| 422 | Coordenada fuera del dominio (`lon=-79`) | `{"detail": {"message": "Invalid request", "errors": ["query.lon: Input should be greater than or equal to -78.0466"]}}` |

| Para quién | Qué busca | Ideas de uso |
|---|---|---|
| Agricultores | Saber si helará en su parcela y hasta cuándo pueden actuar | `frost_protection` en la parcela; si `act_before` no es `null`, cubrir o regar antes de `act_before_local`. |
| Guías y andinistas | La mejor hora para subir | `mountaineering` en la cumbre o el campamento; elegir la primera de `best_windows`. |
| Operadores de dron | Horas con viento por debajo del límite del equipo | `drone_flight` en la zona de vuelo; evitar las horas de `avoid`. |
| Constructoras | La hora del vaciado de concreto | `outdoor_works` en la obra. |

Cada actividad tiene su público en la tabla de reglas de arriba.

### 3.11 `GET /v1/forecasts/{id}/frost`

**Qué hace:** convierte la temperatura de cada píxel en una **probabilidad de helada**: en vez de "mañana 1 °C", dice "84 % de probabilidad de bajar de 2 °C". Un agricultor decide sí o no (cubro el cultivo, riego, guardo el ganado); con un porcentaje cada uno aplica su propio umbral según cuánto le cuesta protegerse.
- **Fórmula:** `p = Φ((threshold_c − T) / σ)`, con `T` la temperatura v10b del píxel en °C, `Φ` la curva normal acumulada y **σ = 0.8 K**, un solo valor para todas las horas y todos los píxeles.
- **No vuelve a correr el modelo:** lee el mapa de T ya guardado y calcula `p` al momento. Por eso no cambia la base de datos ni el `POST`.
- **Por hora** devuelve qué parte del dominio tiene `p ≥ 0.5`, la parte helada esperada (el promedio de `p`), la `p` más alta y dónde está.
- **Opcional:** `p` en celdas (`cells=fila:col,…`, igual que en `GET /v1/forecasts/{id}`) y en un sitio (`lat` y `lon` juntos, el mismo píxel más cercano que usa `point`).
- **`p ≥ 0.5` es lo mismo que `T ≤ threshold_c`.** Por eso `pixels` coincide con el conteo de helada de `alerts` (que usa `T < frost_c`): en las 9 horas del ejemplo, a 0 °C, los dos dan 0, 96, 143, 246, 172, 18, 6, 6 y 0 píxeles. Lo que agrega este endpoint es el grado de seguridad: `expected_area_pct`, `max_p` y la `p` de cada celda o sitio.
- **Fórmulas y código:** [sección 4.3](#43-probabilidad-de-helada-get-frost-y-frostpng).

**De dónde sale σ = 0.8 K.** Lo calibró el análisis de [docs/presentation/04_probabilidad_helada/](../../docs/presentation/04_probabilidad_helada/README.md) y está en [artifacts/frost_sigma.json](artifacts/frost_sigma.json), que el servicio lee al arrancar.
- Se ajustó en el corte de validación **cercano** (17–30 jun 2024): el σ que da el menor puntaje de Brier para 0 °C y 2 °C juntos. Ni un σ por hora, ni por noche/día, ni por altura mejoraron lo suficiente.
- Se probó en el corte **lejano** (1–30 jun 2024), que nunca se usó para ajustar. Noches (00–12 UTC), todo el dominio:

| Umbral | Brier | Mejora frente a la climatología (BSS) | Mejora frente a "v10b sí/no" (BSS) | AUC |
|---|---|---|---|---|
| 0 °C | 0.02018 | +0.527 | +0.259 | 0.9821 |
| 2 °C | 0.03656 | +0.737 | +0.301 | 0.9878 |

- **Límites conocidos** (mismo análisis): el corte lejano habría preferido σ = 1.03 K, porque los días más alejados del entrenamiento tienen más error. A 2 °C la probabilidad se queda corta (cuando dice 25 %, el riesgo ocurre 45 % de las veces). En la franja de 3500–4500 m, a 0 °C, exagera las probabilidades altas. Solo se calibró a 0 °C y 2 °C: los otros umbrales del rango usan el mismo σ sin verificación propia.

**Campos**

| Campo | Dónde va | Tipo | Unidad | Significado | Mínimo | Máximo | Por defecto | Valores de ejemplo reales que funcionan |
|---|---|---|---|---|---|---|---|---|
| `forecast_id` | ruta | UUID | — | Id que devolvió `POST /v1/forecasts` | — | — | obligatorio | el `forecast_id` de tu `POST` |
| `threshold_c` | query | número | °C | La probabilidad es P(T < `threshold_c`) | -5 | 5 | 0 | `0` (helada), `2` (riesgo de helada) |
| `cells` | query | texto | — | Celdas `fila:col` separadas por comas (fila 0–69, 0 = sur; columna 0–34, 0 = oeste); se quitan las repetidas | — | — | sin celdas | `35:17,10:5` |
| `lat` | query | número | grados (negativo = sur) | Latitud de un sitio; va junto con `lon` | -10.2776 | -8.3897 | sin sitio | `-9.86` (sitio a 4371.5 m), `-9.527` (Huaraz) |
| `lon` | query | número | grados (negativo = oeste) | Longitud del sitio; va junto con `lat` | -78.0466 | -77.0900 | sin sitio | `-77.514`, `-77.528` |

Campos de la respuesta:

| Campo | Dónde va | Tipo | Unidad | Significado | Valores de ejemplo reales |
|---|---|---|---|---|---|
| `forecast_id`, `model` | body | UUID, objeto | — | Como en `point` | `"aa16a098-37d6-417c-a99c-48bae0695c52"`, `{"name": "jadnet-v10b", "version": "2026.12.05"}` |
| `threshold_c` | body | número | °C | El umbral pedido | `0.0`, `2.0` |
| `decision_p` | body | número | — | Desde qué `p` un píxel cuenta como helado en `pixels` y `area_pct` | `0.5` |
| `method` | body | texto | — | La fórmula, en inglés | `"p = Phi((threshold_c - T_c) / sigma_k): …"` |
| `calibration` | body | objeto | K, °C | σ (`sigma_k`), umbrales calibrados y cortes de ajuste y de prueba | `{"sigma_k": 0.8, "calibrated_thresholds_c": [0.0, 2.0], "fitted_on": "near", "checked_on": "far"}` |
| `location` | body, solo con `lat` y `lon` | objeto | — | El píxel usado, como en `point` | `{"row": 15, "col": 19, "elevation_m": 4371.5, "distance_km": 0.059, …}` |
| `times[i].valid_time` | body, una entrada por hora | fecha-hora | UTC | Hora | `"2024-07-10T09:00:00Z"` |
| `times[i].pixels` | body, una entrada por hora | entero | píxeles | Píxeles con `p ≥ 0.5` | `246` a 0 °C; `660` a 2 °C (09 UTC) |
| `times[i].area_pct` | body, una entrada por hora | número | % | `pixels` sobre los 2450 píxeles | `10.04`; `26.94` |
| `times[i].expected_area_pct` | body, una entrada por hora | número | % | Promedio de `p` en los 2450 píxeles: la parte helada esperada | `10.22`; `26.25` |
| `times[i].max_p` | body, una entrada por hora | número | 0–1 | La `p` más alta de la hora | `1.0`; `0.009` a las 00 UTC con 2 °C |
| `times[i].max_pixel` | body, una entrada por hora | objeto | grados, m, °C | Dónde está `max_p`: el píxel más frío (`row`, `col`, `lat`, `lon`, `elevation_m`, `t_c`) | `{"row": 44, "col": 20, "lat": -9.07741, "lon": -77.4863, "elevation_m": 4998.0, "t_c": -7.76}` |
| `times[i].point` | body, solo con `lat` y `lon` | objeto | °C, 0–1 | T y `p` en el píxel del sitio | `{"t_c": 1.21, "p": 0.838}` (03 UTC, 2 °C) |
| `times[i].cells` | body, solo con `cells` | lista | — | Cada celda pedida, ordenada por fila y columna, con `lat`, `lon`, `elevation_m`, `t_c` y `p` | `{"row": 35, "col": 17, "lat": -9.32016, "lon": -77.5683, "elevation_m": 3080.9, "t_c": 10.98, "p": 0.0}` |

`p` viene con 3 decimales, así que `1.0` quiere decir "0.9995 o más" y `0.0`, "menos de 0.0005".

**Request**

```http
GET /v1/forecasts/{id}/frost
```

**Response 200** (completa, con el umbral por defecto `threshold_c=0`):

<!-- schema: FrostResponse capture: frost -->
```json
{
  "forecast_id": "aa16a098-37d6-417c-a99c-48bae0695c52",
  "model": {"name": "jadnet-v10b", "version": "2026.12.05"},
  "threshold_c": 0.0,
  "decision_p": 0.5,
  "method": "p = Phi((threshold_c - T_c) / sigma_k): T_c is the v10b temperature of the pixel in °C, Phi the standard normal CDF and sigma_k = 0.8 K, one value for every hour and pixel, fitted on the near validation cut and checked on the far cut at 0 °C and 2 °C; other thresholds reuse the same sigma. A pixel counts as frost when p >= 0.5, i.e. when T_c <= threshold_c.",
  "calibration": {"sigma_k": 0.8, "calibrated_thresholds_c": [0.0, 2.0], "fitted_on": "near", "checked_on": "far"},
  "times": [
    {"valid_time": "2024-07-10T00:00:00Z", "pixels": 0, "area_pct": 0.0, "expected_area_pct": 0.0, "max_p": 0.0, "max_pixel": {"row": 36, "col": 27, "lat": -9.29319, "lon": -77.29494, "elevation_m": 4927.4, "t_c": 3.9}},
    {"valid_time": "2024-07-10T03:00:00Z", "pixels": 96, "area_pct": 3.92, "expected_area_pct": 4.43, "max_p": 1.0, "max_pixel": {"row": 33, "col": 26, "lat": -9.37411, "lon": -77.32228, "elevation_m": 5480.9, "t_c": -5.71}},
    {"valid_time": "2024-07-10T06:00:00Z", "pixels": 143, "area_pct": 5.84, "expected_area_pct": 6.57, "max_p": 1.0, "max_pixel": {"row": 44, "col": 20, "lat": -9.07741, "lon": -77.4863, "elevation_m": 4998.0, "t_c": -6.71}},
    {"valid_time": "2024-07-10T09:00:00Z", "pixels": 246, "area_pct": 10.04, "expected_area_pct": 10.22, "max_p": 1.0, "max_pixel": {"row": 44, "col": 20, "lat": -9.07741, "lon": -77.4863, "elevation_m": 4998.0, "t_c": -7.76}},
    {"valid_time": "2024-07-10T12:00:00Z", "pixels": 172, "area_pct": 7.02, "expected_area_pct": 7.71, "max_p": 1.0, "max_pixel": {"row": 44, "col": 20, "lat": -9.07741, "lon": -77.4863, "elevation_m": 4998.0, "t_c": -7.66}},
    {"valid_time": "2024-07-10T15:00:00Z", "pixels": 18, "area_pct": 0.73, "expected_area_pct": 0.8, "max_p": 1.0, "max_pixel": {"row": 43, "col": 16, "lat": -9.10438, "lon": -77.59563, "elevation_m": 5590.0, "t_c": -3.22}},
    {"valid_time": "2024-07-10T18:00:00Z", "pixels": 6, "area_pct": 0.24, "expected_area_pct": 0.3, "max_p": 0.999, "max_pixel": {"row": 43, "col": 16, "lat": -9.10438, "lon": -77.59563, "elevation_m": 5590.0, "t_c": -2.58}},
    {"valid_time": "2024-07-10T21:00:00Z", "pixels": 6, "area_pct": 0.24, "expected_area_pct": 0.35, "max_p": 0.997, "max_pixel": {"row": 43, "col": 16, "lat": -9.10438, "lon": -77.59563, "elevation_m": 5590.0, "t_c": -2.22}},
    {"valid_time": "2024-07-11T00:00:00Z", "pixels": 0, "area_pct": 0.0, "expected_area_pct": 0.0, "max_p": 0.0, "max_pixel": {"row": 6, "col": 34, "lat": -10.10237, "lon": -77.1036, "elevation_m": 4402.0, "t_c": 3.05}}
  ]
}
```

**Con riesgo de helada, celdas y un sitio:**

```http
GET /v1/forecasts/{id}/frost?threshold_c=2&cells=35:17,10:5&lat=-9.86&lon=-77.514
```

**Response 200** (recortada a las 03 y 06 UTC; la respuesta completa, con las 9 horas, está en [frost_risk_site.response.json](examples/responses/frost_risk_site.response.json)):

<!-- schema: FrostResponse capture: frost_risk_site -->
```json
{
  "forecast_id": "aa16a098-37d6-417c-a99c-48bae0695c52",
  "model": {"name": "jadnet-v10b", "version": "2026.12.05"},
  "threshold_c": 2.0,
  "decision_p": 0.5,
  "method": "p = Phi((threshold_c - T_c) / sigma_k): …",
  "calibration": {"sigma_k": 0.8, "calibrated_thresholds_c": [0.0, 2.0], "fitted_on": "near", "checked_on": "far"},
  "location": {"requested_lat": -9.86, "requested_lon": -77.514, "row": 15, "col": 19, "lat": -9.85961, "lon": -77.51363, "elevation_m": 4371.5, "distance_km": 0.059},
  "times": [
    {
      "valid_time": "2024-07-10T03:00:00Z", "pixels": 348, "area_pct": 14.2, "expected_area_pct": 14.53, "max_p": 1.0,
      "max_pixel": {"row": 33, "col": 26, "lat": -9.37411, "lon": -77.32228, "elevation_m": 5480.9, "t_c": -5.71},
      "point": {"t_c": 1.21, "p": 0.838},
      "cells": [
        {"row": 10, "col": 5, "lat": -9.99448, "lon": -77.89632, "elevation_m": 731.1, "t_c": 14.29, "p": 0.0},
        {"row": 35, "col": 17, "lat": -9.32016, "lon": -77.5683, "elevation_m": 3080.9, "t_c": 10.98, "p": 0.0}
      ]
    },
    {
      "valid_time": "2024-07-10T06:00:00Z", "pixels": 483, "area_pct": 19.71, "expected_area_pct": 19.86, "max_p": 1.0,
      "max_pixel": {"row": 44, "col": 20, "lat": -9.07741, "lon": -77.4863, "elevation_m": 4998.0, "t_c": -6.71},
      "point": {"t_c": 0.11, "p": 0.991},
      "cells": [
        {"row": 10, "col": 5, "lat": -9.99448, "lon": -77.89632, "elevation_m": 731.1, "t_c": 13.21, "p": 0.0},
        {"row": 35, "col": 17, "lat": -9.32016, "lon": -77.5683, "elevation_m": 3080.9, "t_c": 10.07, "p": 0.0}
      ]
    },
    "… 9 horas en total"
  ]
}
```

En el sitio a 4371.5 m, la probabilidad de bajar de 2 °C es 0.838 a las 03 UTC (22:00 de Lima, T = 1.21 °C), 0.991 a las 06 UTC, 1.0 a las 09 UTC (T = -0.66 °C) y 0.997 a las 12 UTC; de día baja a 0.004 o menos. Es el mismo píxel del ejemplo de `frost_protection` de [3.10](#310-get-v1forecastsidrecommendations), que solo dice "riesgo de helada 1.2 °C".

Mismas cabeceras de caché (`Cache-Control: public, max-age=31536000, immutable`, `ETag`) y `304` con `If-None-Match`; cada combinación de `threshold_c`, `cells`, `lat` y `lon` tiene su propio `ETag`.

**Errores** (además de los comunes):

| Código | Cuándo | Body real |
|---|---|---|
| 422 | Umbral fuera de rango (`threshold_c=6`) | `{"detail": {"message": "Invalid request", "errors": ["query.threshold_c: Input should be less than or equal to 5"]}}` |
| 422 | Solo una coordenada (`lat=-9.86` sin `lon`) | `{"detail": {"message": "lat and lon must be sent together", "errors": ["query.lon: Field required when lat is sent"]}}` |
| 422 | Sitio fuera del dominio (`lat=-12.05&lon=-77.04`, Lima) | `{"detail": {"message": "Invalid request", "errors": ["query.lat: Input should be greater than or equal to -10.2776", "query.lon: Input should be less than or equal to -77.09"]}}` |
| 422 | Celda fuera de la malla (`cells=70:0`) | `{"detail": {"message": "Invalid cells", "errors": ["'70:0' is outside the grid (rows 0-69, columns 0-34)"]}}` |

| Para quién | Qué busca | Ideas de uso |
|---|---|---|
| Agricultores, juntas de usuarios de riego | Cuán probable es la helada en su parcela esta noche, no solo la mínima | `lat`/`lon` de la parcela y `threshold_c=2`; cubrir o regar si `point.p` supera su propio umbral (por ejemplo 30 %) |
| Ganaderos de altura (alpacas, ovinos) | Las noches en que conviene guardar a los animales | `point.p` con `threshold_c=0` en el píxel del corral o del pastizal |
| Agencias agrarias, gobiernos regionales | Cuánta área podría helar y con qué seguridad | `expected_area_pct` por hora y `max_pixel` para ubicar el foco |
| Defensa civil | Un aviso con un grado de certeza, no un sí/no | Avisar cuando `pixels` y `max_p` suben en la madrugada; el mapa de [3.12](#312-get-v1forecastsidfrostpng) para el boletín |
| Aseguradoras agrícolas, investigadores | Probabilidades calibradas por celda | `cells` con las parcelas aseguradas o las estaciones |

### 3.12 `GET /v1/forecasts/{id}/frost.png`

**Qué hace:** dibuja la probabilidad de helada de una hora como imagen PNG de 506 × 836 px, con el mismo marco que [3.7](#37-get-v1forecastsidmapsvariablepng): curvas de nivel cada 1000 m y barra de colores. La escala es fija, de 0 a 100 % (azules: más oscuro = más probable), para que los mapas de distintas horas y umbrales se comparen directo. Una línea roja marca dónde la probabilidad cruza 50 %. Se calcula al momento desde el mapa de T guardado, con la misma fórmula y el mismo σ que [3.11](#311-get-v1forecastsidfrost).

**Campos**

| Campo | Dónde va | Tipo | Unidad | Significado | Mínimo | Máximo | Por defecto | Valores de ejemplo reales que funcionan |
|---|---|---|---|---|---|---|---|---|
| `forecast_id` | ruta | UUID | — | Id que devolvió `POST /v1/forecasts` | — | — | obligatorio | el `forecast_id` de tu `POST` |
| `valid_time` | query | fecha-hora ISO 8601 | UTC | Hora a dibujar; una de las `valid_time` del pronóstico, como en `maps` | primera hora del pronóstico | última hora del pronóstico | la primera hora | `2024-07-10T12:00:00Z`, `2024-07-10T00:00:00Z`, `2024-07-11T00:00:00Z` |
| `threshold_c` | query | número | °C | Umbral de la probabilidad | -5 | 5 | 0 | `0`, `2` |

**Request**

```http
GET /v1/forecasts/{id}/frost.png?valid_time=2024-07-10T12:00:00Z&threshold_c=2
```

**Response 200:** `content-type: image/png`, sin JSON. Cabeceras reales del pronóstico de ejemplo (ya borrado; el `ETag` de tu pronóstico será otro):

```http
HTTP/1.1 200 OK
cache-control: public, max-age=31536000, immutable
etag: "8ee65b6ab5ec6df974c2cbf33bc68529"
content-length: 160013
content-type: image/png
```

Tamaños reales a las 12 UTC ([map_frost](examples/responses/map_frost.response.json), [map_frost_risk](examples/responses/map_frost_risk.response.json)): 153 395 bytes con 0 °C y 160 013 con 2 °C.

| P(T < 0 °C), 2024-07-10 12 UTC | P(T < 2 °C), 2024-07-10 12 UTC |
|---|---|
| ![Probabilidad de helada](examples/responses/map_frost.png) | ![Probabilidad de riesgo de helada](examples/responses/map_frost_risk.png) |

**Errores** (además de los comunes):

| Código | Cuándo | Body real |
|---|---|---|
| 422 | Hora que no está en el pronóstico (`2024-07-12T06:00:00Z`) | `{"detail": {"message": "The forecast has no valid_time 2024-07-12T06:00:00+00:00", "errors": ["Available: 2024-07-10T00:00:00+00:00, 2024-07-10T03:00:00+00:00, 2024-07-10T06:00:00+00:00, 2024-07-10T09:00:00+00:00, 2024-07-10T12:00:00+00:00, 2024-07-10T15:00:00+00:00, 2024-07-10T18:00:00+00:00, 2024-07-10T21:00:00+00:00, 2024-07-11T00:00:00+00:00"]}}` |
| 422 | Umbral fuera de rango | el mismo cuerpo que en [3.11](#311-get-v1forecastsidfrost) |

| Para quién | Qué busca | Ideas de uso |
|---|---|---|
| Municipios, agencias agrarias | Un mapa de "dónde podría helar" para el boletín de la mañana | `frost.png` de las 09 o 12 UTC (04:00 o 07:00 de Lima) con `threshold_c=2` |
| Cooperativas, radios locales | Una imagen que se entienda sin leer números | Reenviar el PNG por WhatsApp; la línea roja separa "más probable que no" |
| Frontend web o app | Una capa lista para un `<img>` | Carrusel de las horas de la noche con las URLs de la [guía para el frontend](#5-guía-para-el-frontend) |

---

### 3.13 `GET /v1/gfs/latest`

El GFS **de hoy**, en el formato exacto de la entrada del modelo. El servicio lo baja de Open-Meteo con [service/core/gfs_forecast.py](service/core/gfs_forecast.py), copia sin cambios del `gfs_forecast.py` del repositorio oficial de la hackathon: modelo `gfs_global`, grilla de 0.25° de 17 × 13, RH en %, T en K y U y V en m/s. [service/core/live_gfs.py](service/core/live_gfs.py) lo envuelve así:

- **Caché.** Una sola descarga sirve a todos los pedidos. Se guarda en memoria y en disco (`GFS_CACHE_DIR/latest.npz`; en compose, el volumen `gfs-cache`) y se renueva cuando tiene más de `GFS_CACHE_MAX_AGE_H` horas (3 por defecto; el GFS sale cada 6 h). La descarga completa cuenta como unas 221 llamadas al plan gratis de Open-Meteo, por eso nunca se descarga en cada pedido.
- **Respaldo.** Al arrancar, el servicio lanza la primera descarga en segundo plano. Si una renovación falla o tarda más de `GFS_WAIT_S` segundos (Open-Meteo caído o con límite 429), responde con la descarga anterior, con `stale: true` y el motivo en `warning`. Solo responde `503` si nunca hubo una descarga.
- **Días disponibles.** Baja 48 h hacia atrás y 120 h hacia adelante. `days` lista los días UTC con la ventana recomendada completa (de las 12 UTC del día anterior a las 12 UTC del siguiente, 49 horas), y `default_day` es la noche que empieza hoy en Lima (Lima hoy + 1).

```bash
curl -s localhost:8000/v1/gfs/latest | jq '{fetched_at, stale, warning, start_time, end_time, hours, days, default_day}'
```

```json
{
  "fetched_at": "2026-12-07T23:31:11.969619Z",
  "stale": false,
  "warning": null,
  "start_time": "2026-12-05T23:00:00Z",
  "end_time": "2026-12-12T22:00:00Z",
  "hours": 168,
  "days": ["2026-12-07", "2026-12-08", "2026-12-09", "2026-12-10", "2026-12-11"],
  "default_day": "2026-12-08"
}
```

`data` es el cubo `(hours, 17, 13, 4)` en float32 little-endian y orden C (hora, fila, columna, variable), en base64. La fila 0 es el norte y la columna 0 el oeste, igual que `X` de `train.npz` y `gfs.frames[i]` del `POST`. El frontend lo decodifica para armar el mismo `POST /v1/forecasts` que con el archivo de julio y agosto de 2024, y para dibujar los bloques de 27 km.

### 3.14 `POST /v1/forecasts/live`

El pronóstico de hoy en un solo paso. Toma de la descarga anterior la ventana de 49 horas del día `day` y corre exactamente lo mismo que `POST /v1/forecasts`: el mismo modelo, la misma respuesta y lo mismo que se guarda en la base. Acepta los mismos campos que ese `POST`, salvo `gfs`: `target_times`, `cells`, `client_reference` y `mode`.

```bash
# La noche que empieza hoy en Lima (día por defecto), modelo completo
curl -s -X POST localhost:8000/v1/forecasts/live -H 'content-type: application/json' -d '{}' \
  | jq '{forecast_id, client_reference, latency_ms, input, horas: (.forecasts | length), warnings}'
# Un día concreto, solo las 04:00 de Lima, modo rápido
curl -s -X POST localhost:8000/v1/forecasts/live -H 'content-type: application/json' \
  -d '{"day": "2026-12-09", "target_times": ["2026-12-09T09:00:00Z"], "mode": "fast"}'
```

Sin `client_reference`, se guarda `gfs-live <día> (descarga <hora UTC>)`. Responde `422` si `day` no tiene la ventana completa en la descarga actual (`errors` lista los días disponibles) y `503` si todavía no hay ninguna descarga. Si la descarga es vieja (`stale`), la respuesta trae la cabecera `X-GFS-Warning`.

**Ojo con la temporada.** El modelo se entrenó con febrero a junio de 2024. En otras épocas del año, como la temporada de lluvias de diciembre, el día del año queda fuera de lo que vio al entrenar: los mapas son la salida del modelo, pero no tenemos verdad WRF para medir su error en esos meses.

## 4. Cómo se calculan las alertas, la probabilidad de helada y las recomendaciones

Ninguno de estos productos vuelve a correr el modelo. Todos parten de los cuatro mapas guardados de cada hora (RH en %, T en K, U y V en m/s, 70×35 píxeles) y se calculan en cada `GET`. Las alertas y las recomendaciones son **reglas fijas con umbrales escritos en el código**, no modelos entrenados. Lo único ajustado con datos es el σ de la probabilidad de helada.

```mermaid
flowchart LR
    M["Mapas guardados de una hora<br/>rh %, t K, u y v m/s · 70×35"] --> D["Variables derivadas<br/>T en °C, velocidad, dirección,<br/>punto de rocío, sensación térmica"]
    D --> A["alerts<br/>3 máscaras sobre el dominio<br/>o bajo max_elevation_m"]
    M --> F["frost<br/>p = Φ((θ − T)/σ) en cada píxel"]
    D --> P["point<br/>serie del píxel más cercano"]
    D --> R["recommendations<br/>reglas de la actividad<br/>en el píxel más cercano"]
    A --> L["nivel por hora:<br/>none, low, moderate, high"]
    R --> W["puntaje por hora, ventanas,<br/>act_before y resumen"]
```

### 4.1 Variables derivadas

Todas están en [core/products.py](service/core/products.py), salvo la sensación térmica y la hora local, que están en [core/recommendations.py](service/core/recommendations.py). En las fórmulas, $u$ es el viento de oeste a este y $v$ de sur a norte, los dos en m/s.

- **Temperatura en °C** (`KELVIN`, [products.py:20](service/core/products.py#L20)): $T_c = T_K - 273.15$.
- **Velocidad del viento** (`wind_speed`, [products.py:192](service/core/products.py#L192)): $V = \sqrt{u^2 + v^2}$, en m/s.
- **Dirección del viento** (`wind_direction`, [products.py:205](service/core/products.py#L205)): $\text{dir} = \operatorname{atan2}(-u,\,-v)\cdot\frac{180}{\pi} \bmod 360$. Es la convención meteorológica: **de dónde viene** el viento, en grados en sentido horario desde el norte (0 = del norte, 90 = del este). Solo sale en `point` (`wind_direction_deg`).
- **Flechas del PNG de viento** (`add_wind_arrows`, [render.py:60](service/core/render.py#L60)): se dibujan con `quiver(u, v)`, así que apuntan **hacia donde va** el viento (lo contrario de `wind_direction_deg`). Hay una cada 3 píxeles. La escala se fija para que el viento más fuerte de toda la hora mida 0.3 pulgadas, aunque su píxel no tenga flecha, con 1 m/s como mínimo de esa escala.
- **Punto de rocío** (fórmula de Magnus, `dew_point_c`, [products.py:218](service/core/products.py#L218)), con $a = 17.62$, $b = 243.12$ y la RH puesta en 0.1 % como mínimo:

  $$\gamma = \ln\frac{\max(RH,\,0.1)}{100} + \frac{a\,T_c}{b + T_c} \qquad T_d = \frac{b\,\gamma}{a - \gamma}$$

  Solo sale en `point` (`dew_point_c`). Ninguna alerta ni regla lo usa.
- **Sensación térmica** (fórmula de Environment Canada / NWS 2001, `wind_chill_c`, [recommendations.py:307](service/core/recommendations.py#L307)), con el viento en km/h, $V_{kmh} = 3.6\,V$:

  $$WC = \begin{cases} 13.12 + 0.6215\,T_c - 11.37\,V_{kmh}^{0.16} + 0.3965\,T_c\,V_{kmh}^{0.16} & \text{si } T_c \le 10 \text{ y } V_{kmh} \ge 4.8 \\ T_c & \text{en otro caso} \end{cases}$$

  La usan las reglas de `mountaineering` y sale en `times[i].conditions.wind_chill_c` de las recomendaciones.
- **Hora local** (`LIMA`, [recommendations.py:20](service/core/recommendations.py#L20)): UTC−5 fijo, sin horario de verano. Las 03 UTC son las 22:00 del día anterior en Lima.
- **Píxel más cercano a un sitio** (`nearest_pixel`, [products.py:169](service/core/products.py#L169)): la fila es la de `wrf_lats` más cercana a `lat` y la columna la de `wrf_lons` más cercana a `lon`, cada una por separado (la malla es regular). La distancia que se informa (`distance_km`, [products.py:152](service/core/products.py#L152)) es la aproximación equirectangular:

  $$d = \sqrt{\big(\Delta\text{lat}\cdot 110.57\big)^2 + \big(\Delta\text{lon}\cdot 111.32\cdot\cos\overline{\text{lat}}\big)^2}\ \text{km}$$

### 4.2 Alertas (`GET …/alerts`)

Código: `hour_alerts` ([products.py:309](service/core/products.py#L309)), `hazard` ([products.py:269](service/core/products.py#L269)) y `alert_level` ([products.py:294](service/core/products.py#L294)). Los cuatro parámetros y sus límites están en `AlertQuery` ([schemas.py:368](service/schemas.py#L368)):

| Parámetro | Símbolo | Por defecto | Rango aceptado |
|---|---|---|---|
| `frost_c` | $\theta_f$ | 0 °C | −30 a 15 |
| `wind_ms` | $v_f$ | 12 m/s | 0 a 60 |
| `dry_rh` | $h_s$ | 20 % | 0 a 100 |
| `max_elevation_m` | $z_{max}$ | sin límite | 115.3 m o más |

**Píxeles considerados.** $C$ es el conjunto de píxeles con terreno a $z_{max}$ o menos (`considered_mask`, [products.py:254](service/core/products.py#L254)); sin `max_elevation_m` son los 2450.

**Las tres máscaras, por hora.** Las tres comparaciones son **estrictas**:

| Amenaza | Un píxel de $C$ cuenta si | Peor píxel (`worst`) |
|---|---|---|
| `frost` | $T_c < \theta_f$ | el de menor $T_c$ |
| `strong_wind` | $V > v_f$ | el de mayor $V$ |
| `dry_air` | $RH < h_s$ | el de menor $RH$ |

Para cada amenaza, `pixels` es el número de píxeles que cuentan y

$$\text{area\_pct} = 100\cdot\frac{\text{pixels}}{\#C}$$

Si `pixels` es 0, `worst` es `null`.

**Nivel de la hora.** Se toma el área más grande de las tres, $A = \max(\text{área}_{frost},\ \text{área}_{wind},\ \text{área}_{dry})$, y se compara con `LEVEL_BANDS` ([products.py:24](service/core/products.py#L24)):

| $A$ | Nivel |
|---|---|
| $A = 0$ | `none` |
| $0 < A < 10$ | `low` |
| $10 \le A < 30$ | `moderate` |
| $A \ge 30$ | `high` |

`overall_level` es el nivel más alto de todas las horas, en el orden `none < low < moderate < high` (`highest_level`, [products.py:336](service/core/products.py#L336)). El nivel solo mira **cuánta área** está afectada, no qué tan extremo es el peor píxel: un solo píxel a −8 °C da `low`.

### 4.3 Probabilidad de helada (`GET …/frost` y `frost.png`)

Código: `frost_probability` ([products.py:440](service/core/products.py#L440)), `hour_frost` ([products.py:458](service/core/products.py#L458)) y `frost_frame` ([handlers.py:1056](service/handlers.py#L1056)).

**La fórmula.** Para cada píxel $i$, con $\theta$ = `threshold_c` (de −5 a 5 °C, 0 por defecto) y $\sigma = 0.80$ K (`sigma_k.all` de [artifacts/frost_sigma.json](artifacts/frost_sigma.json)):

$$p_i = \Phi\!\left(\frac{\theta - T_{c,i}}{\sigma}\right) \qquad \Phi(z) = \tfrac{1}{2}\operatorname{erfc}\!\left(-\frac{z}{\sqrt{2}}\right)$$

En palabras: si la temperatura real es la del modelo más un error normal de media 0 y desvío σ, $p_i$ es la probabilidad de que la real quede por debajo de $\theta$. Con $T_c = \theta$ la probabilidad es 0.5; un σ más frío, $\Phi(1) = 0.841$.

**Lo que se informa por hora:**
- `pixels` = número de píxeles con $p_i \ge 0.5$ (`FROST_DECISION_P`). Como $\Phi(z) \ge 0.5 \iff z \ge 0$, es lo mismo que $T_{c,i} \le \theta$.
- `area_pct` = $100\cdot\text{pixels}/2450$. Siempre sobre el dominio completo: este endpoint no tiene `max_elevation_m`.
- `expected_area_pct` = $100\cdot\frac{1}{2450}\sum_i p_i$, la parte helada esperada.
- `max_p` y `max_pixel`: la $p$ del **píxel más frío**. Se busca por la T mínima y no por la $p$ máxima porque $p$ baja cuando sube T, y lejos del umbral muchas $p$ valen exactamente 1.
- `point` y `cells`: $p$ en el píxel del sitio y en las celdas pedidas.

**Diferencia con `alerts`.** `alerts` cuenta $T_c < \theta_f$ y `frost` cuenta $T_c \le \theta$. Los conteos solo se separan si un píxel cae exactamente en el umbral; en las 9 horas del ejemplo, a 0 °C, coinciden (sección [3.11](#311-get-v1forecastsidfrost)).

**El PNG** ([render.py:164](service/core/render.py#L164)) pinta $100\,p$ con la escala fija de 0 a 100 % (paleta `PuBu`). La línea roja de 50 % solo se dibuja si el mapa cruza ese valor.

**Cómo se calibró σ** (campo `how` de [frost_sigma.json](artifacts/frost_sigma.json) y [docs/presentation/04_probabilidad_helada/README.md](../../docs/presentation/04_probabilidad_helada/README.md), sección "Cómo se eligió σ"):
- Se probaron σ de 0.10 a 4.00 K, cada 0.01 K. Se eligió el de menor puntaje de Brier en el corte de validación **cercano** (17–30 jun 2024, 104 frames cada 3 h), sumando los umbrales 0 °C y 2 °C sobre los 2450 píxeles:

  $$\text{BS} = \frac{1}{N}\sum_{k=1}^{N}(p_k - o_k)^2 \qquad o_k = 1 \text{ si la T del WRF quedó bajo el umbral, si no } 0$$

- También se probaron un σ para la noche y otro para el día, uno por hora UTC y uno por franja de altura. Una variante solo se usaba si bajaba el Brier en al menos 2 % en validación cruzada por días alternos dentro del corte cercano. Ninguna lo logró, así que quedó un solo σ, sin término de sesgo.
- Se comprobó en el corte **lejano** (1–30 jun 2024), que no se usó para ajustar. Los resultados están en la [sección 3.11](#311-get-v1forecastsidfrost). El corte lejano habría preferido σ = 1.03 K (`far_sigma_preferred_info_only`); el servicio no lo usa.
- Al arrancar, `FrostCalibration.from_dict` ([products.py:371](service/core/products.py#L371)) exige `method = "gaussian"`, `layout = "single"` y un σ positivo y finito. Si no se cumple, el modelo no carga.

**Ejemplo con números reales** (sitio a 4371.5 m, `threshold_c=2`, respuesta [frost_risk_site.response.json](examples/responses/frost_risk_site.response.json)): a las 03 UTC el píxel tiene $T_c = 1.21$ °C, así que $z = (2 - 1.21)/0.8 = 0.9875$ y $p = \Phi(0.9875) = 0.838$, el valor de `point.p`. A las 09 UTC, $T_c = -0.66$ °C da $z = 3.325$ y $p = 0.9996$, que con 3 decimales sale `1.0`.

### 4.4 Recomendaciones (`GET …/recommendations`)

Código: [core/recommendations.py](service/core/recommendations.py). El handler toma el píxel más cercano al sitio, saca su serie con `site_conditions` y llama a `recommend` ([recommendations.py:474](service/core/recommendations.py#L474)).

#### Las reglas de cada actividad

Cada regla mira una variable y tiene un rango **ideal** y un rango **tolerado**, más ancho. Los límites son inclusivos y un lado vacío queda abierto (`within`, [recommendations.py:71](service/core/recommendations.py#L71)). La etiqueta cambia según el resultado: la de la columna "Etiqueta" cuando es ideal, y las que se indican cuando solo es tolerada o falla.

**`spraying`**: Fumigación y aplicación de agroquímicos ([recommendations.py:163](service/core/recommendations.py#L163))

| Etiqueta | Variable | Ideal (puntaje 1) | Tolerado (puntaje 0.5) | Unidad |
|---|---|---|---|---|
| viento | `wind_speed_ms` | 1 ≤ V ≤ 4 | 1 ≤ V ≤ 5 | m/s |
| temperatura | `t_c` | 10 ≤ T ≤ 25 | 8 ≤ T ≤ 28 | °C |
| humedad | `rh` | 50 ≤ RH ≤ 80 | 40 ≤ RH ≤ 85 | % |
| sin helada (si falla: "helada") | `t_c` | T ≥ 0 | T ≥ 0 | °C |

**`frost_protection`**: Protección de cultivos y ganado ante heladas ([recommendations.py:169](service/core/recommendations.py#L169))

| Etiqueta | Variable | Ideal (puntaje 1) | Tolerado (puntaje 0.5) | Unidad |
|---|---|---|---|---|
| sin riesgo de helada (tolerado: "riesgo de helada"; si falla: "helada") | `t_c` | T ≥ 2 | T ≥ 0 | °C |

**`mountaineering`**: Ascenso y trekking de alta montaña ([recommendations.py:173](service/core/recommendations.py#L173))

| Etiqueta | Variable | Ideal (puntaje 1) | Tolerado (puntaje 0.5) | Unidad |
|---|---|---|---|---|
| viento | `wind_speed_ms` | V ≤ 6 | V ≤ 10 | m/s |
| sensación térmica | `wind_chill_c` | WC ≥ −10 | WC ≥ −15 | °C |

**`drone_flight`**: Vuelos de dron ([recommendations.py:177](service/core/recommendations.py#L177))

| Etiqueta | Variable | Ideal (puntaje 1) | Tolerado (puntaje 0.5) | Unidad |
|---|---|---|---|---|
| viento | `wind_speed_ms` | V ≤ 5 | V ≤ 8 | m/s |
| temperatura | `t_c` | T ≥ 0 | T ≥ −10 | °C |
| humedad | `rh` | RH ≤ 80 | RH ≤ 90 | % |

**`crop_drying`**: Secado al aire libre de granos y cosechas ([recommendations.py:182](service/core/recommendations.py#L182))

| Etiqueta | Variable | Ideal (puntaje 1) | Tolerado (puntaje 0.5) | Unidad |
|---|---|---|---|---|
| humedad | `rh` | RH ≤ 40 | RH ≤ 50 | % |
| temperatura | `t_c` | T ≥ 15 | T ≥ 10 | °C |
| viento | `wind_speed_ms` | 2 ≤ V ≤ 5 | 1 ≤ V ≤ 6 | m/s |

**`outdoor_works`**: Obras y vaciado de concreto ([recommendations.py:187](service/core/recommendations.py#L187))

| Etiqueta | Variable | Ideal (puntaje 1) | Tolerado (puntaje 0.5) | Unidad |
|---|---|---|---|---|
| temperatura | `t_c` | 10 ≤ T ≤ 25 | 5 ≤ T ≤ 30 | °C |
| viento | `wind_speed_ms` | V ≤ 6 | V ≤ 10 | m/s |
| sin helada (si falla: "helada") | `t_c` | T ≥ 0 | T ≥ 0 | °C |

La regla "sin helada" (`NO_FROST`, [recommendations.py:162](service/core/recommendations.py#L162)) tiene el mismo rango ideal y tolerado, así que vale 1 o 0, nunca 0.5.

#### Cómo se califica una hora

Paso 1, cada regla $j$ (`Rule.check`, [recommendations.py:122](service/core/recommendations.py#L122)):

$$s_j = \begin{cases} 1 & \text{si el valor está en el rango ideal} \\ 0.5 & \text{si solo está en el tolerado} \\ 0 & \text{si está fuera} \end{cases}$$

Paso 2, la hora (`assess`, [recommendations.py:337](service/core/recommendations.py#L337)), con $n$ reglas. **El mínimo decide el estado y el promedio decide el puntaje:**

$$S = \begin{cases} 0 & \text{si } \min_j s_j = 0 \\ \frac{1}{n}\sum_j s_j & \text{en otro caso} \end{cases} \qquad \text{estado} = \begin{cases} \texttt{good} & \text{si } \min_j s_j = 1 \\ \texttt{fair} & \text{si } \min_j s_j = 0.5 \\ \texttt{poor} & \text{si } \min_j s_j = 0 \end{cases}$$

Cada regla deja una razón con el formato `"{etiqueta} {valor con 1 decimal} {unidad} {marca}"`, con la marca ✓ (ideal), ~ (tolerado) o ✗ (falla). Por ejemplo, `"viento 10.4 m/s ✗"`.

#### Cómo se arman las ventanas

`best_windows` ([recommendations.py:357](service/core/recommendations.py#L357)):
1. **Calidad buscada:** `good` si hay al menos una hora `good`; si no, `fair`.
2. **Recorrido:** se recorren las horas en orden. Una hora con la calidad buscada se une a la ventana abierta si está a 3 h o menos de la anterior (`SLOT_GAP`); si no, abre una ventana nueva. Una hora con otro estado cierra la ventana abierta. Cuando la calidad buscada es `good`, una hora `fair` también corta.
3. **Puntaje de la ventana:** el promedio de los puntajes de sus horas.
4. **Orden:** primero la de más horas, después la de mayor puntaje y después la que empieza antes. `best_windows[0]` es "la mejor".
5. Si no hay horas `good` ni `fair`, la lista queda vacía.

**`avoid`:** todas las horas `poor`, con solo las razones de las reglas que fallan.

**`act_before`** (`first_frost`, [recommendations.py:382](service/core/recommendations.py#L382)), **solo en `frost_protection`:** la primera hora `poor` (helada, $T_c < 0$). Si no hay ninguna, la primera `fair` (riesgo, $0 \le T_c < 2$). Si tampoco hay, `null`. En las demás actividades siempre es `null`.

#### La frase del resumen

**`frost_protection`** (`frost_summary`, [recommendations.py:428](service/core/recommendations.py#L428)), con "mínima" = la $T_c$ más baja de todas las horas:
- sin `act_before`: `"Sin riesgo de helada en los {n} horarios pronosticados (mínima {T} °C)."`
- `act_before` con helada: `"Helada prevista desde el {fecha y hora} hora de Lima (mínima {T} °C[, con riesgo desde el {hora}]): proteja cultivos y ganado antes de esa hora."`. El tramo "con riesgo desde" aparece si la primera hora que no es `good` es anterior a la primera helada.
- `act_before` con solo riesgo: `"Riesgo de helada desde el {fecha y hora} hora de Lima (mínima {T} °C, sin bajar de 0 °C): prepare la protección antes de esa hora."`

**Las otras cinco** (`activity_summary`, [recommendations.py:450](service/core/recommendations.py#L450)):
- la mejor ventana es `good`: `"Mejor ventana para {propósito}: {ventana} hora de Lima; {k} de los {n} horarios pronosticados tienen condiciones buenas."`
- la mejor ventana es `fair`: `"Ningún horario pronosticado es ideal para {propósito}; el más aceptable es {ventana} hora de Lima."`
- no hay ventanas: `"Ningún horario pronosticado es apto para {propósito} en este punto; el factor limitante más frecuente es: {etiqueta}."`. La etiqueta es la que más veces falló entre todas las horas.

#### Ejemplo 1, paso a paso: `frost_protection` en un sitio a 4371.5 m

Request `activity=frost_protection&lat=-9.86&lon=-77.514`. El píxel más cercano es el 15:19, a 4371.5 m y a 0.059 km del punto pedido. La respuesta completa está en la [sección 3.10](#310-get-v1forecastsidrecommendations) y en [recommendations_frost_protection_frost_site.response.json](examples/responses/recommendations_frost_protection_frost_site.response.json).

Hay una sola regla: ideal $T_c \ge 2$, tolerado $T_c \ge 0$.

| `valid_time` (UTC) | Lima | $T_c$ (°C) | Resultado de la regla | $s$ | $S$ | Estado |
|---|---|---|---|---|---|---|
| 10/07 00:00 | 09/07 19:00 | 7.26 | ≥ 2 → ideal | 1 | 1.0 | `good` |
| 10/07 03:00 | 09/07 22:00 | 1.21 | entre 0 y 2 → tolerado | 0.5 | 0.5 | `fair` |
| 10/07 06:00 | 10/07 01:00 | 0.11 | entre 0 y 2 → tolerado | 0.5 | 0.5 | `fair` |
| 10/07 09:00 | 10/07 04:00 | −0.66 | < 0 → falla | 0 | 0.0 | `poor` |
| 10/07 12:00 | 10/07 07:00 | −0.24 | < 0 → falla | 0 | 0.0 | `poor` |
| 10/07 15:00 | 10/07 10:00 | 4.14 | ideal | 1 | 1.0 | `good` |
| 10/07 18:00 | 10/07 13:00 | 6.43 | ideal | 1 | 1.0 | `good` |
| 10/07 21:00 | 10/07 16:00 | 5.27 | ideal | 1 | 1.0 | `good` |
| 11/07 00:00 | 10/07 19:00 | 6.10 | ideal | 1 | 1.0 | `good` |

1. **Ventanas.** Hay horas `good`, así que se buscan esas. La de 10/07 00 UTC queda sola, porque la siguiente (03 UTC) es `fair` y la corta. De 15 UTC a 00 UTC del 11/07 hay 4 horas `good` separadas por 3 h: una ventana. Se ordenan por número de horas: primero la de 4 horas (puntaje 1.0) y después la de 1. Es justo el `best_windows` de la respuesta.
2. **`avoid`:** las dos horas `poor`, 09 y 12 UTC, con `"helada -0.7 °C ✗"` y `"helada -0.2 °C ✗"`.
3. **`act_before`:** la primera hora `poor` es la de 09 UTC → `"2024-07-10T09:00:00Z"` (04:00 de Lima).
4. **Resumen.** La mínima es −0.66 °C, que sale como "-0.7". La primera hora que no es `good` es la de 03 UTC (22:00 del 09/07 en Lima), anterior a la helada, así que se agrega el tramo "con riesgo desde". Resultado: `"Helada prevista desde el 10/07 a las 04:00 hora de Lima (mínima -0.7 °C, con riesgo desde el 09/07 a las 22:00): proteja cultivos y ganado antes de esa hora."`

#### Ejemplo 2: `outdoor_works` en Huaraz (varias reglas y una hora que corta la ventana)

Request `activity=outdoor_works&lat=-9.53&lon=-77.53` (píxel 27:18, 3187.2 m; respuesta en [recommendations_outdoor_works.response.json](examples/responses/recommendations_outdoor_works.response.json)). Las reglas son temperatura (ideal 10–25, tolerado 5–30 °C), viento (ideal ≤ 6, tolerado ≤ 10 m/s) y sin helada.

| UTC | $T_c$ | $V$ (m/s) | temperatura | viento | sin helada | $S$ | Estado |
|---|---|---|---|---|---|---|---|
| 10/07 00 | 6.25 | 1.90 | 0.5 | 1 | 1 | (0.5+1+1)/3 = 0.833 | `fair` |
| 10/07 03 | 10.46 | 10.42 | 1 | **0** (> 10) | 1 | 0 | `poor` |
| 10/07 06 | 9.79 | 8.97 | 0.5 | 0.5 | 1 | (0.5+0.5+1)/3 = 0.667 | `fair` |
| 10/07 09 | 8.92 | 7.66 | 0.5 | 0.5 | 1 | 0.667 | `fair` |
| 10/07 12 | 8.62 | 5.47 | 0.5 | 1 | 1 | 0.833 | `fair` |
| 10/07 15 | 14.04 | 6.74 | 1 | 0.5 | 1 | 0.833 | `fair` |
| 10/07 18 | 17.32 | 6.63 | 1 | 0.5 | 1 | 0.833 | `fair` |
| 10/07 21 | 15.89 | 7.52 | 1 | 0.5 | 1 | 0.833 | `fair` |
| 11/07 00 | 6.59 | 0.54 | 0.5 | 1 | 1 | 0.833 | `fair` |

- **Ninguna hora es `good`** (todas tienen al menos una regla en 0.5), así que se buscan ventanas `fair`. La hora `poor` de 03 UTC corta: queda una ventana de 1 hora (10/07 00 UTC, puntaje 0.833) y otra de 7 horas (de 06 UTC a 00 UTC del 11/07) con puntaje $(2\cdot 0.667 + 5\cdot 0.833)/7 = 0.786$. Gana la de 7 horas por tener más horas, aunque su puntaje sea menor.
- **Resumen:** como la mejor ventana es `fair`: `"Ningún horario pronosticado es ideal para trabajar en obra o vaciar concreto; el más aceptable es el 10/07 de 01:00 a 19:00 hora de Lima."`
- **Sensación térmica de las 09 UTC** (sale en `conditions` aunque esta actividad no la use): $V_{kmh} = 3.6 \cdot 7.66 = 27.58$ y $V_{kmh}^{0.16} = 1.700$, así que $WC = 13.12 + 0.6215\cdot 8.92 - 11.37\cdot 1.700 + 0.3965\cdot 8.92\cdot 1.700 = 5.35$ °C. La respuesta dice 5.34, porque usa los valores sin redondear. A las 21 UTC, con $T_c = 15.89 > 10$, la sensación térmica es igual a T.

---

## 5. Guía para el frontend

**Mostrar imágenes.** Los links de `links.maps` son URLs absolutas: van directo en un `<img>`. No hace falta descargar el PNG con JavaScript.

```html
<img src="http://localhost:8000/v1/forecasts/<id>/maps/t.png?valid_time=2024-07-10T06%3A00%3A00Z" alt="Temperatura 06 UTC">
```

```js
// forecast = body del POST o del GET
forecast.links.maps.forEach((m, i) => addSlide(m.valid_time, m.t, m.rh, m.wind, forecast.forecasts[i].summary));
```

- **Host de los links:** los links se arman con el host al que llegó el request. Si el navegador llama a `http://localhost:8000`, los links salen con ese host. Si es el backend del front el que llama a `http://model-api:8000` dentro de la red de Docker, los links salen con `model-api:8000`, y el navegador no puede abrirlos. En ese caso, o el navegador llama a la API por su dirección pública, o el backend reemplaza el prefijo.

**Probabilidad de helada.** Sus URLs no están en `links` (el body del pronóstico no cambió); se arman con el `forecast_id`:

```html
<img src="http://localhost:8000/v1/forecasts/<id>/frost.png?valid_time=2024-07-10T12%3A00%3A00Z&threshold_c=2" alt="Probabilidad de T < 2 °C, 12 UTC">
```

```js
// p en la parcela, hora por hora: times[i].point.p va de 0 a 1
const r = await fetch(`${API}/v1/forecasts/${id}/frost?threshold_c=2&lat=${lat}&lon=${lon}`);
const {times} = await r.json();
times.forEach(t => addRow(t.valid_time, `${Math.round(100 * t.point.p)} %`, t.point.t_c));
```

- muestra `p` como porcentaje y deja que el usuario elija su umbral de acción (por ejemplo, "cubrir desde 30 %"); `p ≥ 0.5` equivale a `T ≤ threshold_c`;
- para el mapa interactivo usa `cells` o el PNG: el JSON sin `cells` no trae la `p` de los 2450 píxeles, solo el resumen por hora;
- la escala del PNG es siempre 0–100 %, así que dos horas o dos umbrales se comparan sin reescalar.

**Por qué no leer la base directo:**
- **Está cerrada al navegador.** Postgres no se publica fuera de la red de Docker, y no hay ninguna API pública sobre las tablas. Abrirla obligaría a poner credenciales de la base en el navegador.
- **Las imágenes no existen en la base.** Solo se guardan los mapas numéricos; los PNG, las series, las alertas y las recomendaciones los calcula la API en cada pedido.
- **Los mapas son difíciles de leer bien.** Son arreglos `real[2450]` (fila 0 = sur). Además, con `extra_float_digits = 0` Postgres redondea cada `real` a 6 cifras cuando lo envía en texto; la API los lee en formato binario para evitarlo.
- **La API es el contrato estable.** Valida, cachea y documenta las respuestas (`/docs`). Las tablas pueden cambiar sin aviso.

**CORS.** Para que un navegador en otro origen pueda llamar a la API, ese origen tiene que estar en `CORS_ORIGINS`. Es una lista separada por comas, y `*` permite cualquier origen. En [docker/docker-compose.yaml](../../docker/docker-compose.yaml), el default es `http://localhost:3000`. Están permitidos los métodos `GET`, `POST` y `DELETE`, y el navegador puede leer las cabeceras `Location` y `ETag`. Si la variable está vacía, CORS está desactivado. Con docker compose, `CORS_ORIGINS` se lee de la shell (o de `docker/.env`), **no** del `.env` de la raíz: la entrada `environment:` del compose tiene prioridad sobre `env_file`. Si no está definida se usa `http://localhost:3000`; para desactivar CORS hay que definirla vacía (`CORS_ORIGINS= docker compose …`). Para un front en Vite, por ejemplo:

```bash
CORS_ORIGINS=http://localhost:5173,http://localhost:3000 docker compose -f docker/docker-compose.yaml up -d model-api
```

**Caché (ETag y 304).** Todos los `GET` de un pronóstico guardado traen `Cache-Control: public, max-age=31536000, immutable` y un `ETag`:
- el navegador guarda las imágenes y los JSON, y no vuelve a pedirlos mientras los tenga;
- si se piden con `fetch` y `If-None-Match`, la API responde `304` sin body;
- el `ETag` depende de la URL completa (host y query incluidos): cada imagen, cada punto y cada combinación de umbrales tiene el suyo.

**Cuánto tarda un `POST` y cómo manejarlo.** En el contenedor Docker de la sección 7, el modelo tardó de 6.1 a 7.3 s (`latency_ms`), y el `POST` completo, visto desde el cliente, de 7.7 a 9.7 s (en una captura aislada, 14.3 s). Por eso:
- muestra un spinner y desactiva el botón mientras espera; usa un timeout de al menos 30 s;
- haz **un solo `POST` por día o ventana GFS**, guarda el `forecast_id` (en la URL, `localStorage` o tu backend) y reutiliza sus `links`. Cada `POST` vuelve a ejecutar el modelo y crea un pronóstico nuevo;
- si solo te interesan algunos sitios, envía `cells` (la respuesta baja de 620025 a 8941 bytes en el ejemplo). Si te interesan pocas horas, envía `target_times`: con menos horas el modelo tiene menos trabajo;
- si el tiempo importa más que el último decimal, envía `"mode": "fast"`: en la medición de la sección 1 el modelo tardó 1974.6 ms en lugar de 6895.4 ms, con diferencias de hasta 0.298 K en T y 2.612 % en RH frente al `full` ([modo rápido](#modo-rápido-mode-fast)).

**Dibujar el mapa desde el JSON (alternativa interactiva).** Para tooltips, una escala de colores propia o capas sobre Leaflet o Mapbox, usa la malla completa (un `POST` o `GET` sin `cells`):
- `forecasts[i].grid.t` es una lista de 70 filas por 35 columnas, en K;
- **la fila 0 es el sur**, así que hay que invertir las filas para dibujar con el norte arriba;
- las coordenadas de cada píxel están en `grid.lats` (70 valores) y `grid.lons` (35 valores), en la raíz de la respuesta.

```js
const {lats, lons} = forecast.grid;              // 70 latitudes (sur→norte), 35 longitudes (oeste→este)
const tC = forecast.forecasts[i].grid.t.map(row => row.map(k => k - 273.15));
// celda (r, c) → [lats[r], lons[c]]; para un <canvas> con el norte arriba, dibujar tC[69 - y][x]
```

---

## 6. Base de datos

La base es Postgres 17 en el contenedor `db` de [docker/docker-compose.yaml](../../docker/docker-compose.yaml) (base `andes`, volumen `pg-data`). Solo la toca [service/repository.py](service/repository.py) (`PostgresForecastRepository`), con un pool de conexiones de `psycopg_pool` que se abre al arrancar ([main.py:39](service/main.py#L39)): 10 s para conectar y `sslmode=disable` dentro de la red de Docker (`prefer` por defecto fuera de Compose).

Las tablas están en [sql/schema.sql](sql/schema.sql), que es idempotente. El contenedor `db` lo corre cuando crea la base (volumen vacío) y `ensure_schema` ([repository.py:123](service/repository.py#L123)) la ejecuta al arrancar; si la base no responde en ese momento, la vuelve a intentar al empezar cada `save`, `get` o `delete` hasta que funcione una vez (si falla, ese pedido responde `503`). Desde ahí ya no la vuelve a ejecutar en ese proceso. `ping` no la ejecuta.

| Tabla | Una fila por | Columnas |
|---|---|---|
| `public.forecasts` | pronóstico | `id` (uuid, PK), `created_at`, `model_name`, `model_version`, `client_reference`, `input_start` (primer frame GFS), `input_hours`, `target_times` (timestamptz[]), `latency_ms`, `mode` (`full` o `fast`) |
| `public.forecast_maps` | hora predicha | `forecast_id` (FK, `on delete cascade`), `valid_time`, `rh`, `t`, `u`, `v` (`real[2450]` cada uno, fila 0 = sur), PK `(forecast_id, valid_time)` |

```mermaid
erDiagram
    forecasts ||--o{ forecast_maps : "una fila por hora predicha"
    forecasts {
        uuid id PK
        timestamptz created_at "not null, default now()"
        text model_name "not null"
        text model_version "not null"
        text client_reference "puede ser null"
        timestamptz input_start "hora del primer frame GFS"
        integer input_hours "check mayor que 0"
        timestamptz_array target_times "check al menos 1"
        real latency_ms "tiempo del modelo"
        text mode "full o fast, default full"
    }
    forecast_maps {
        uuid forecast_id PK, FK "on delete cascade"
        timestamptz valid_time PK
        real_array rh "2450 valores, %"
        real_array t "2450 valores, K"
        real_array u "2450 valores, m/s"
        real_array v "2450 valores, m/s"
    }
```

En el diagrama, `timestamptz_array` es `timestamptz[]` y `real_array` es `real[]` (Mermaid no acepta corchetes en el tipo). Además hay un índice `forecasts_created_at_idx` sobre `created_at desc`.

- **Columna `mode`:** se agregó después de la primera versión con `alter table … add column if not exists mode text not null default 'full' check (mode in ('full', 'fast'))` en [sql/schema.sql](sql/schema.sql). Se aplica con el resto del esquema; las filas anteriores quedan como `full`, que es como se hicieron.
- **Seguridad:** RLS está activado y sin políticas, así que la Data API pública no puede leer ni escribir. El servicio se conecta con el rol de la base.

### Qué se guarda y cuándo: el `POST`

Solo `POST /v1/forecasts` escribe, y lo hace **una vez**, después de que el modelo terminó y antes de responder:

```mermaid
sequenceDiagram
    autonumber
    participant C as Cliente
    participant L as FastAPI, bucle de eventos
    participant W as Hilo del threadpool
    participant M as V10bForecaster
    participant R as repository.save
    participant DB as Postgres
    C->>L: POST /v1/forecasts con frames GFS
    L->>L: lee el body, 422 si no es JSON válido
    L->>L: resuelve las dependencias, 503 sin modelo o sin base
    L->>L: pydantic valida ForecastRequest
    alt body inválido
        L-->>C: 422 ErrorResponse
    end
    L->>W: create_forecast es def, corre en un hilo
    W->>W: build_series y select_targets, 422 si las horas no sirven
    W->>M: predict en CPU, torch.inference_mode
    M-->>W: mapas de forma horas x 4 x 70 x 35, float32
    W->>R: save con un ForecastRecord y un uuid4 nuevo
    R->>DB: toma una conexión del pool y abre una transacción
    R->>DB: INSERT en public.forecasts, 1 fila
    R->>DB: executemany INSERT en public.forecast_maps, 1 fila por hora
    alt sin errores
        R->>DB: COMMIT al salir del bloque
        W->>W: forecast_response desde memoria, no relee la base
        W-->>C: 201, Location y Cache-Control no-store
    else psycopg.Error en un INSERT, o PoolTimeout sin conexión libre en 30 s
        R->>DB: ROLLBACK si la transacción ya estaba abierta
        R-->>W: StorageUnavailableError
        W-->>C: 503, el modelo corrió pero no se guardó
    end
```

- **Una sola transacción** ([repository.py:165](service/repository.py#L165)): `with self._pool.connection() as conn, conn.transaction(), conn.cursor() as cur`. Si falla cualquier `INSERT`, no queda nada guardado: ni la fila de `forecasts` ni mapas sueltos.
- **Qué va en cada `INSERT`:** en `forecasts`, la fila de metadatos (`id`, `created_at`, nombre y versión del modelo, `client_reference`, `input_start`, `input_hours`, `target_times`, `latency_ms`, `mode`). En `forecast_maps`, un `executemany` con una tupla por hora: `(forecast_id, valid_time, rh, t, u, v)`. Cada canal de 70×35 se aplana fila por fila (`channel.ravel().tolist()`, fila 0 = sur) y se convierte con `%s::real[]`.
- **Siempre se guarda la malla completa.** Aunque el `POST` pida `cells`, la base recibe los 2450 píxeles de cada hora; `cells` solo recorta la respuesta. Un `GET` posterior sin `cells` devuelve la malla completa.
- **Si la base falla después de la inferencia,** el cliente recibe `503` y el pronóstico se pierde: no hay reintento ni cola. Hay que repetir el `POST`.

### Qué se lee en cada `GET` y qué se calcula al leer

| Endpoint | Qué hace con la base | Qué calcula después, en memoria |
|---|---|---|
| `GET /health` | `ping`: `select 1`, esperando 5 s como máximo por una conexión (`PING_TIMEOUT_S`) | nada |
| `GET /v1/model`, `GET /v1/activities` | nada | la ficha o el catálogo, desde el modelo cargado y el código |
| `GET /v1/forecasts/{id}` y todos los productos | `load` → `repository.get` ([repository.py:183](service/repository.py#L183)) | el body del producto (sección [4](#4-cómo-se-calculan-las-alertas-la-probabilidad-de-helada-y-las-recomendaciones)) o el PNG |
| `DELETE /v1/forecasts/{id}` | `delete from public.forecasts where id = %s` | nada |

- **`repository.get` hace dos `SELECT` en la misma conexión, con un cursor binario** (`binary=True`, filas como diccionarios): `select * from public.forecasts where id = %s` y, si existe, `select rh, t, u, v from public.forecast_maps where forecast_id = %s order by valid_time`. El formato binario importa: si la sesión tiene `extra_float_digits = 0` (lo fijan algunos poolers), en texto cada `real` se redondearía a 6 cifras significativas (hasta 5e-4 K en las temperaturas). `record_from_rows` ([repository.py:236](service/repository.py#L236)) rearma los mapas como float32 de forma `(horas, 4, 70, 35)` y redondea `latency_ms` a 0.1 ms (se guarda como `real`), para que el `GET` devuelva lo mismo que el `POST`.
- **Antes de la base se validan los parámetros** que no dependen del pronóstico: `cells`, el par `lat`/`lon` de `frost` y el píxel más cercano. Un parámetro inválido responde `422` sin tocar la base.
- **Caché HTTP, no del servidor.** El servicio no guarda en memoria los pronósticos ni los productos: cada `GET` vuelve a leer la base y, si hace falta, a calcular. Lo que ahorra trabajo es el navegador o un proxy: con `Cache-Control: public, max-age=31536000, immutable` no vuelve a pedir la URL, y con `If-None-Match` recibe `304` sin que el servicio arme el body. El `304` igual pasa por la lectura de la base (ver [Arquitectura](#arquitectura-de-la-api)).
- **`DELETE`** borra una fila de `forecasts`; sus filas de `forecast_maps` se borran solas por `on delete cascade`. Si no había fila (`rowcount` 0), responde `404`. Las copias ya guardadas en navegadores o proxies no se pueden retirar.

### Lo que nunca se guarda

- **El GFS de entrada** (los frames). Solo quedan `input_start` e `input_hours`, que bastan para recalcular los avisos de contexto.
- **Las respuestas:** los avisos (`warnings`), los `links` y el resumen min/media/máx se recalculan en cada lectura.
- **Los productos:** la serie de un punto, las alertas, la probabilidad de helada y las recomendaciones se calculan en cada `GET` desde los mapas guardados. Como un pronóstico no cambia, el resultado es siempre el mismo y se puede cachear.
- **Las imágenes PNG**, tanto los mapas como `frost.png`: se dibujan en cada pedido con Matplotlib.
- **La selección de `cells`** del `POST`.

### Concurrencia: qué pasa con varios pedidos a la vez

- **Un proceso, varios hilos.** El contenedor corre un solo proceso `uvicorn` (`CMD` del [Dockerfile](Dockerfile), sin `--workers`). Todos los endpoints de [api.py](service/api.py) son `def`, no `async def`, así que FastAPI corre cada uno en un hilo de su threadpool (el límite por defecto de AnyIO, 40 hilos; el código no lo cambia). Mientras un `POST` calcula, el bucle de eventos sigue atendiendo otros pedidos.
- **Dos `POST` sí corren en paralelo.** No hay ningún lock alrededor de `predict`: cada uno usa su hilo y los dos comparten el mismo modelo en memoria y la misma CPU. PyTorch usa `TORCH_THREADS` hilos (4 por defecto, `torch.set_num_threads` en [main.py:72](service/main.py#L72)), un valor global del proceso. Por eso cada `POST` tarda más cuando hay otro en curso; en la [sección 7.5](#75-requisitos-y-latencias-medidas) hay mediciones hechas con otros clientes usando la API.
- **Dentro de un pedido nada corre en paralelo.** Inferencia, guardado y respuesta van uno detrás de otro. Las U-Nets se evalúan una por una, en lotes de 16 frames (`BATCH_SIZE` en [core/unets.py](service/core/unets.py)).
- **Pool de conexiones:** `min_size=1`, `max_size=DATABASE_POOL_SIZE` (4 por defecto). Cada `save`, `get`, `delete` o `ping` toma una conexión y la devuelve al terminar. Si las 4 están ocupadas, el pedido espera una libre durante el tiempo por defecto de `psycopg_pool` (30 s; solo `ping` lo baja a 5 s). Si no llega, `PoolTimeout` es un `psycopg.Error`, así que la API responde `503`.
- **Los PNG se pueden dibujar a la vez:** [core/render.py](service/core/render.py) usa objetos `Figure` de Matplotlib, sin el estado global de `pyplot`.

### Restos antiguos

Las tablas de la API anterior (`public.predictions` y `public.prediction_requests`) y el índice `forecast_maps_valid_time_idx`, que ninguna consulta usaba, siguen en la base. Se pueden borrar a mano (`DROP TABLE public.prediction_requests, public.predictions; DROP INDEX forecast_maps_valid_time_idx;`) cuando ya nadie los use. El servicio **no** lo hace.

---

## 7. Pesos, ejecución y recursos

### 7.1 Los pesos (bundle en `artifacts/`)

| Ruta | Contenido | Tamaño |
|---|---|---|
| `manifest.json` | Nombre, versión, score de Kaggle, receta, requisitos de entrada, componentes (carpeta de run, época, parámetros y peso de cada U-Net) e inventario de archivos con sus tamaños | 13 kB |
| `static.npz` | DEM y coordenadas de ambas mallas | 10 kB |
| `frost_sigma.json` | σ de la probabilidad de helada (0.8 K), cómo se ajustó y sus métricas en el corte lejano; copia de [docs/presentation/04_probabilidad_helada/frost_sigma.json](../../docs/presentation/04_probabilidad_helada/frost_sigma.json). `V10bForecaster.load` lo lee al arrancar y no arranca si falta o si no es la gaussiana de un solo σ | 2 kB |
| `unets/*.pt` + `unets/members.json` | 28 checkpoints livianos (`state_dict`, normalizador y receta de entrada; cargan con `weights_only=True`) | 2211 MiB |
| `linear/kernel_ridge.npz` | 3 kernel ridges en forma dual (features de las 2812 filas de entrenamiento) | 202.5 MiB |
| `linear/mos.npz` | 6 MOS locales (coeficientes de T/U/V promediados y 5 juegos de RH) | 480.7 MiB |
| `linear/day_mos.npz` | MOS de vista diaria | 34.2 MiB |
| `linear/utc00_mix8.npz` | 19 ridges por píxel del mapa de 00 UTC | 29.3 MiB |

- **Fuera de git:** `unets/` y `linear/` están en `.gitignore` porque son demasiado grandes (un checkpoint supera el límite de 100 MB por archivo de GitHub). `static.npz` también queda fuera, por la regla `*.npz` del repositorio. En git solo están `manifest.json` y `frost_sigma.json`. El Dockerfile copia `artifacts/` entera, así que los dos entran en la imagen.
- **Formato:** todos los `.npz` cargan con `allow_pickle=False` y guardan sus metadatos como JSON en la clave `meta`.

**Bajar el bundle del volumen de Modal**, desde la raíz del repositorio:

```bash
.venv/bin/modal volume get --force jadnet-artifacts api_bundle /tmp/api_bundle
mv /tmp/api_bundle/api_bundle/unets /tmp/api_bundle/api_bundle/linear /tmp/api_bundle/api_bundle/static.npz app_modelo/artifacts/
```

**Regenerarlo desde los runs.** Corre en Modal y lee `train.npz` y los runs guardados:

```bash
MODAL_MODULE=modal_app.app_check scripts/modal_analysis.sh --script scripts/api_bundle/export_unets.py --tag <tag> --big
MODAL_MODULE=modal_app.app_check scripts/modal_analysis.sh --script scripts/api_bundle/export_ridge_mos.py --tag <tag> --big
MODAL_MODULE=modal_app.app_check scripts/modal_analysis.sh --script scripts/api_bundle/export_day_mix8.py --tag <tag> --big
.venv/bin/python scripts/api_bundle/write_manifest.py app_modelo/artifacts      # después de bajar el bundle
```

### 7.2 Variables de entorno

| Variable | Default | Uso |
|---|---|---|
| `DATABASE_HOST`, `DATABASE_USER`, `DATABASE_PASSWORD` | sin valor | Conexión a Postgres; Docker Compose las fija para el contenedor `db` (`db` / `andes` / `andes-local`). Sin ellas el servicio arranca pero no puede guardar: `POST /v1/forecasts` responde 503 y `/health` dice `degraded`. |
| `DATABASE_PORT`, `DATABASE_NAME`, `DATABASE_POOL_SIZE` | 5432, postgres, 4 | Puerto, nombre de la base y tamaño del pool de conexiones. |
| `BUNDLE_DIR` (o `API_BUNDLE_DIR`) | `artifacts/` de esta carpeta | Carpeta del bundle. |
| `TORCH_THREADS` | 4 | Hilos de CPU de PyTorch. |
| `DATABASE_SSLMODE` | `prefer` | `sslmode` de libpq. Docker Compose usa `disable` con el contenedor `db`. |
| `GFS_LIVE` | `true` | Descargar el GFS actual de Open-Meteo. Con `false`, `GET /v1/gfs/latest` y `POST /v1/forecasts/live` responden 503. |
| `GFS_CACHE_DIR` | `cache/` de esta carpeta (en compose: el volumen `gfs-cache` en `/app/cache`) | Dónde se guarda la última descarga (`latest.npz`). |
| `GFS_CACHE_MAX_AGE_H` | 3 | Horas tras las que se renueva la descarga (el GFS sale cada 6 h). |
| `GFS_PAST_HOURS`, `GFS_FORECAST_HOURS` | 48, 120 | Horas hacia atrás y hacia adelante que se descargan (5 días con ventana completa). |
| `GFS_WAIT_S` | 20 | Segundos que un pedido espera una renovación antes de recibir la descarga anterior. |
| `CORS_ORIGINS` | vacío (en `docker-compose.yaml`: `http://localhost:3000` si no está definida) | Orígenes de navegador permitidos, separados por comas; `*` permite cualquiera; vacío desactiva CORS. Con compose se lee de la shell o de `docker/.env`, no del `.env` de la raíz (sección 5). |

### 7.3 Correr con Docker

Desde la raíz del repositorio. Las variables de la base vienen de `.env` (salvo `CORS_ORIGINS`, ver sección 5) y la API queda en el puerto 8000:

```bash
docker compose -f docker/docker-compose.yaml up --build -d model-api
docker compose -f docker/docker-compose.yaml stop model-api     # detener (down borra el contenedor y la red)
```

- **Imagen:** multi-stage sobre `python:3.14-slim`, con usuario sin privilegios (uid 10001) y torch para CPU.
- **Orden de capas:** `artifacts/` se copia antes que `service/`, así que un cambio de código no vuelve a copiar la capa de pesos.
- **Healthcheck:** llama a `/health` cada 5 s durante el arranque (período de arranque de 120 s) y después cada 30 s.

### 7.4 Correr sin Docker

```bash
cd backend/app_model
pip install -r requirements.txt
set -a; source ../.env; set +a
uvicorn service.main:app --host 0.0.0.0 --port 8000
```

- **En macOS:** `torch==2.15.0+cpu` solo tiene wheels para Linux y Windows, así que `pip install -r requirements.txt` falla. Instala primero el torch normal de PyPI y después el resto:

```bash
pip install torch==2.15.0
grep -v '^torch==' requirements.txt > /tmp/requirements-macos.txt && pip install -r /tmp/requirements-macos.txt
```

**Probar con el request de ejemplo:**

```bash
curl -s -X POST localhost:8000/v1/forecasts -H 'content-type: application/json' \
     -d @examples/request_example.json -D - -o /tmp/forecast.json
curl -s "localhost:8000/v1/forecasts/<id>/maps/rh.png?valid_time=2024-07-10T12:00:00Z" -o rh.png
curl -s "localhost:8000/v1/forecasts/<id>/alerts?max_elevation_m=4000"
curl -s -X DELETE "localhost:8000/v1/forecasts/<id>"
```

### 7.5 Requisitos y latencias medidas

**En Docker** (Docker Desktop 29.1.2 en macOS Apple Silicon, linux/aarch64, 12 CPU, VM de 7.653 GiB, `TORCH_THREADS=4`; medido cuando la base aún era un Postgres remoto, así que las latencias de la base hoy son menores con el contenedor `db` local):

| Medida | Valor |
|---|---|
| Imagen | 3.19 GB de contenido (7.63 GB en disco). Capas: pesos 3.1 GB, entorno de Python 1.18 GB |
| Primer build | 389.5 s |
| Arranque | Modelo cargado en 3.7 s; arranque completo en 5.5 s (incluye revisar el esquema de la base); sano 12 s después del `up` |
| Memoria | 3.406 y 3.923 GiB después de cargar (dos arranques); máximo de 4.232 GiB durante las pruebas, muestreado cada 1–2 s, así que pudo haber picos breves más altos |
| `POST` del ejemplo (49 frames, 9 horas, malla completa) | Modelo (`latency_ms`): de 6086 a 7346 ms en 8 corridas. Pared vista por el cliente: 9.0 a 9.7 s en las pruebas, 7.7 y 8.0 s con curl y 7.8 s y 14.3 s en la captura de los ejemplos |
| `POST` del ejemplo en modo rápido (`"mode": "fast"`) | Modelo (`latency_ms`): 1974.6 ms, frente a 6895.4 ms del `full` en la misma sesión (una corrida de cada uno, [sección 1](#modo-rápido-mode-fast)); 2657.7 ms en la prueba funcional, con `cells`. Esa sesión tenía la Mac con swap y otros clientes usando la API, así que las paredes del cliente (25.4 y 10.7 s) no son comparables con las de esta tabla |
| `GET` de un PNG | Mediana de 1.42 a 1.48 s y máximo de 1.70 a 2.47 s en las pruebas (27 PNG por corrida); de 1.39 a 2.32 s con curl (dos capturas) |
| `GET` del pronóstico, del punto o de las alertas (curl) | 1.39, 1.36 y 1.27 s en una captura; 1.62 (2.54 con `cells`), 1.60 y 2.38 s en otra |
| `GET /health` (curl) | 0.47 a 0.51 s |
| `GET /v1/model` y `/v1/activities` (curl) | 7 ms y 5 ms (no usan la base) |
| Ida y vuelta a la base desde el contenedor | 468 a 471 ms por una transacción con `SELECT 1` y commit; 156 a 160 ms por un `SELECT 1` en autocommit |

- **Los `GET` de 1.3–2.5 s se explican sobre todo por la distancia a la base:** cada transacción cuesta unos 470 ms de ida y vuelta. Los endpoints que no tocan la base responden en milisegundos.
- **Hilos de PyTorch.** Se dejó 4 porque fue lo más rápido. Tres `POST` por configuración dieron, como `latency_ms`:

| `TORCH_THREADS` | `latency_ms` de 3 `POST` |
|---|---|
| 4 | 7262.8, 6335.4, 6085.7 |
| 8 | 6902.3, 7054.3, 7193.2 |
| 12 | 7882.7, 7515.0, 7332.2 |

**En Modal** (contenedor de 16 vCPU, `TORCH_THREADS=16`, tres corridas de [tests/check_equivalence.py](tests/check_equivalence.py)):

| Medida | Valor |
|---|---|
| Carga del bundle al arrancar | 7.3, 9.5 y 10.3 s |
| Memoria residente máxima | 5.9 GB después de cargar; de 6.39 a 6.46 GB como máximo durante la inferencia |
| Un día (8 horas objetivo, ventana de 49 frames) | Mediana de 3.8, 4.9 y 7.8 s según la corrida (máximo de 8.5 y 9.0 s en dos corridas; en la otra hubo un día aislado de 59.1 s) |
| Por hora objetivo | 0.48, 0.61 y 0.98 s según la corrida (mediana del día dividida por 8) |
| `POST /v1/forecasts` completo (49 frames, malla completa) | 3.7, 5.6 y 7.2 s de pared; la respuesta pesa 0.55 MB con 8 horas y 0.62 MB con 9 |
| `GET` del pronóstico, del punto o de las alertas | 6 a 33 ms |
| `GET` de un PNG | 213 a 470 ms |

**Requisitos:**
- **Dónde se va el tiempo:** casi todo en las 28 U-Nets; los modelos lineales pesan poco. Por eso el modo rápido, con 8 U-Nets, baja el tiempo del modelo a 0.286 del `full` en la medición de la sección 1.
- **Memoria:** en Docker, con 4 hilos, el máximo medido fue 4.232 GiB; en Modal, con 16 hilos, 6.46 GB. Lo prudente es reservar **al menos 8 GB** para el contenedor.
- **CPU:** con 4 hilos en Apple Silicon, el modelo tardó de 6 a 7 s por `POST`. Con menos CPU tardará más; no lo medimos.

---

## 8. Pruebas

**Pruebas rápidas** ([tests/test_api.py](tests/test_api.py)). Usan un modelo falso y un repositorio en memoria, así que no necesitan pesos ni base de datos. Cubren validación, errores, links, caché y `304`, CORS, `DELETE`, recomendaciones, el catálogo de actividades, los límites de `lat`/`lon` y de `max_elevation_m` contra `artifacts/static.npz`, que los ejemplos de respuesta de OpenAPI coincidan con las respuestas reales y el modo rápido: que sin `mode` todo siga igual, que `fast` llegue al modelo, se guarde y vuelva, que `turbo` dé `422`, que `fast` sean las 4 primeras U-Nets de cada familia con 0.6 / 0.4, y que con la receta v10b real solo cambie la parte de U-Nets y nunca las 00 UTC. También la probabilidad de helada: la fórmula (0.5 en el umbral, Φ(1) un σ más frío, simetría), que `artifacts/frost_sigma.json` cargue como un solo σ y que se rechacen otros formatos, los conteos y el píxel más frío de cada hora (también cuando muchas `p` valen exactamente 1), las celdas y el sitio (el mismo píxel que `point`), los límites de `threshold_c`, el `422` con una sola coordenada, el PNG con su `304` sin dibujar, los parámetros en OpenAPI y que el ejemplo de `FrostResponse` en Swagger sea la respuesta grabada. Última corrida: **68 pasaron en 7.07 s**: 58 de aquí y 10 de [tests/test_live_gfs.py](tests/test_live_gfs.py), que prueba el GFS en vivo con un Open-Meteo falso: caché, descarga vieja, ventana y `POST /v1/forecasts/live` ([log](tests/logs/test_api.log)).

**Ejemplos del README** ([tests/test_readme_examples.py](tests/test_readme_examples.py)). Sin red ni modelo. Cada bloque JSON marcado con `<!-- schema: Modelo capture: nombre -->` tiene que validar contra su modelo de [service/schemas.py](service/schemas.py), no usar campos que el modelo no declara y ser igual a la respuesta grabada en [examples/responses/](examples/responses/) en todo lo que no está recortado con `"…"`. También valida contra los modelos cada respuesta grabada, completa y recortada. Última corrida: **82 pasaron en 0.63 s** ([log](tests/logs/test_readme_examples.log)).

```bash
cd backend/app_model && python -m pytest tests/test_api.py tests/test_live_gfs.py tests/test_readme_examples.py -q
```

**Volver a grabar los ejemplos** (cuando cambie el modelo o una respuesta; con el contenedor arriba). Los del modo rápido y la comparación `fast` contra `full` se graban aparte con `API_URL=http://localhost:8000 python examples/capture_fast_mode.py | tee examples/responses/fast_vs_full.log`, y los de la probabilidad de helada con `API_URL=http://localhost:8000 python examples/capture_frost.py | tee examples/responses/frost.log` (además recalcula cada `p` desde la T del pronóstico, compara los conteos con `T ≤ threshold_c` y el píxel más frío, revisa el `304` y termina con `checks failed: 0`). El script hace el `POST` de [examples/request_example.json](examples/request_example.json), llama a todos los endpoints, guarda request y respuesta de cada llamada en `examples/responses/` y borra el pronóstico al final, aunque falle una llamada. Después hay que copiar al README los valores nuevos: `test_readme_examples.py` falla mientras no coincidan.

```bash
cd backend/app_model && API_URL=http://localhost:8000 python examples/capture_responses.py
```

**Pruebas de funcionamiento contra la API en marcha** ([tests/functional/test_live_api.py](tests/functional/test_live_api.py)). Recorren el contenedor de punta a punta con el request de ejemplo:
- `/health`, `/v1/model` y `/v1/activities`;
- el `POST` (201, `Location`, `no-store`, las 9 horas, sin avisos, links absolutos);
- la comparación con la submission de Kaggle hora por hora;
- el `GET` por id (igual al body del `POST`) y con `cells`;
- los 27 PNG de `links.maps`;
- el punto, las alertas y las 6 actividades;
- las cabeceras de caché y el `304`, y el preflight de CORS;
- los errores `422` (forma, NaN, hora 04 UTC, 97 frames, id que no es UUID, actividad `surfing`) y `404`;
- el modo rápido: `GET /v1/model` lista 28 y 8 U-Nets, el pronóstico `full` no trae `mode`, un `POST` con `"mode": "fast"` trae las mismas 9 horas con `"mode": "fast"`, las 00 UTC iguales al `full`, el `GET` devuelve lo mismo, y al final se borra;
- la probabilidad de helada con `threshold_c=2`, dos celdas y un sitio: las 9 horas, `pixels` igual a los píxeles con `T ≤ 2 °C`, `max_pixel` en el píxel más frío, cada `p` igual a la recalculada desde la T del pronóstico, dos PNG de `frost.png` y el `422` con una sola coordenada;
- el `DELETE` (204 y después 404 en todos los endpoints, también `frost`).

**Contrato de Swagger contra la API en marcha** ([tests/functional/test_openapi_contract.py](tests/functional/test_openapi_contract.py)). Lee el `/openapi.json` del contenedor y comprueba que todo lo que ofrece Swagger funcione:
- con un pronóstico creado desde el request de ejemplo, llama a cada parámetro de cada `GET` con su valor por defecto, su mínimo, su máximo, cada valor del enum y cada ejemplo, y espera `2xx`; justo por debajo del mínimo o por encima del máximo espera `422`;
- en el body del `POST`, cada ejemplo de campo, `minItems`/`maxItems`, `maxLength` y los límites de fila y columna de `cells` deben responder `201`, y un paso más allá, `422`;
- cada ejemplo con nombre del `POST` (`single_frame`) debe responder `201`;
- todo `forecast_id` es un UUID cuya descripción dice que sale de `POST /v1/forecasts`.

Al final borran lo que crearon, aunque falle una prueba. Necesitan la base de datos real y leen `submissions/final_blend_v10b_mix8_day_w13_fields.npz`. Desde la raíz del repositorio:

```bash
docker compose -f docker/docker-compose.yaml up --build -d model-api
API_URL=http://localhost:8000 .venv/bin/python -m pytest backend/app_model/tests/functional -q -s
```

Si el servidor corre sin `CORS_ORIGINS`, agrega `LIVE_CORS_ORIGIN=` para saltar la prueba de CORS.

**Última corrida contra el contenedor** (7 de diciembre de 2026, con el GFS en vivo ya agregado): **33 pasaron y 1 se saltó en 253.47 s** ([log](tests/logs/functional.log)). Se salta `test_matches_kaggle_submission` porque `submissions/final_blend_v10b_mix8_day_w13_fields.npz` sale del entrenamiento y no está en este repositorio. Modelo: 8792.9 ms completo y 2624.7 ms rápido; descarga de un PNG: mediana 816.8 ms, máximo 1707.9 ms. **La corrida anterior, con ese archivo** (después de agregar la probabilidad de helada): **34 pasaron en 654.13 s**: 27 de `test_live_api.py` y 7 de `test_openapi_contract.py`. El contrato de Swagger ya recorre los parámetros de `frost` y `frost.png` (`threshold_c` en -5, 0, 2 y 5 y un paso afuera, `cells`, `lat`, `lon` y `valid_time`). La Mac estaba cargada (otros procesos usaban la CPU y la misma API): el `POST` del ejemplo tardó 29444.4 ms de modelo, la mediana de descarga de un PNG fue 1935.7 ms y el máximo 7571.5 ms. Las pruebas borran lo que crean, aunque fallen. Máximo de |diferencia| contra la submission por hora (RH / T / U / V), igual que en la corrida anterior:

| Hora (UTC) | RH | T | U | V |
|---|---|---|---|---|
| 2024-07-10 00 y 2024-07-11 00 | 0.0005 | 0.0005 | 0.0005 | 0.0005 |
| 2024-07-10 03 | 0.0042 | 0.0013 | 0.0016 | 0.0016 |
| 2024-07-10 06 | 0.0042 | 0.0013 | 0.0012 | 0.0018 |
| 2024-07-10 09 | 0.0053 | 0.0015 | 0.0015 | 0.0016 |
| 2024-07-10 12 | 0.0052 | 0.0017 | 0.0019 | 0.0013 |
| 2024-07-10 15 | 0.0050 | 0.0015 | 0.0013 | 0.0017 |
| 2024-07-10 18 | 0.0058 | 0.0019 | 0.0014 | 0.0013 |
| 2024-07-10 21 | 0.0040 | 0.0016 | 0.0013 | 0.0013 |

**Equivalencia completa** (33 días; sección 1). Necesita el bundle en el volumen y corre en Modal:

```bash
MODAL_MODULE=modal_app.app_check scripts/modal_analysis.sh --script app_modelo/tests/check_equivalence.py --tag <tag> --big
```

La corrida guarda en `analysis/<tag>/responses/` las respuestas de sus `GET` (JSON y PNG) como ejemplos reales. Los ejemplos de [examples/responses/](examples/responses/) son otra cosa: los genera [examples/capture_responses.py](examples/capture_responses.py) contra el contenedor Docker (sección 3).

---

## 9. El agente usa esta API

El agente (`agent-api`, carpeta [backend/app_agent/](../app_agent/)) ya no llama al endpoint antiguo `POST /v1/predictions`. Sus herramientas ([tools/forecast_tools.py](../app_agent/tools/forecast_tools.py) y [tools/catalog_tools.py](../app_agent/tools/catalog_tools.py), con el cliente HTTP de [tools/model_api.py](../app_agent/tools/model_api.py)) leen un pronóstico ya creado por su `forecast_id` (el que está en pantalla en el frontend) con `GET /v1/forecasts/{id}`, `point`, `frost`, `alerts` y `recommendations`, y el catálogo con `GET /v1/model` y `GET /v1/activities`. El agente no hace `POST`: no corre el modelo.

El GFS operativo ya está conectado: la API lo descarga de Open-Meteo ([3.13](#313-get-v1gfslatest)) y el frontend arma con él el pronóstico de hoy (o de los días de julio y agosto de 2024 del test, para comparar). El agente lee el pronóstico que el usuario tiene en pantalla, sea de hoy o del archivo.

---

## 10. Estructura del código

```
app_modelo/
├── Dockerfile, .dockerignore, requirements.txt
├── artifacts/                 bundle v10b y frost_sigma.json (sección 7.1; unets/, linear/ y static.npz fuera de git)
├── examples/                  cliente simulado, request de ejemplo, capture_responses.py, capture_fast_mode.py,
│                              capture_frost.py y respuestas reales
├── sql/                       schema.sql (tablas actuales)
├── tests/                     test_api.py, test_live_gfs.py y test_readme_examples.py (rápidas), check_equivalence.py (Modal)
│                              y functional/ (API en marcha: test_live_api.py y test_openapi_contract.py)
└── service/
    ├── main.py                app + lifespan: carga el modelo y el pool una sola vez; CORS
    ├── api.py                 solo endpoints: cada uno llama a una función de handlers.py
    ├── handlers.py            request → proceso → response de cada endpoint (links, caché, errores)
    ├── schemas.py             modelos de request y de response
    ├── dependencies.py        modelo y repositorio desde app.state
    ├── repository.py          Postgres
    ├── settings.py            variables de entorno
    └── core/
        ├── grid.py, timeline.py    mallas, interpolación bilineal, serie GFS y regla de horas vecinas
        ├── features.py             campos GFS derivados de los modelos lineales
        ├── network/, unets.py      JADNet (solo inferencia) y el ensamble de 28 U-Nets
        ├── kernel_ridge.py, mos.py, day_mos.py, utc00_map.py
        ├── blend.py                V10bForecaster (receta v10b)
        ├── modes.py                modos full y fast (cuántas U-Nets corre cada uno)
        ├── render.py, products.py  PNG, serie de un punto, alertas y probabilidad de helada
        └── recommendations.py      reglas de las 6 actividades
```

**Capas:**
- **[api.py](service/api.py):** solo funciones de endpoint. Cada una recibe el request ya validado por pydantic, llama a una función de [handlers.py](service/handlers.py) y devuelve lo que esta retorna.
- **[handlers.py](service/handlers.py):** arma la respuesta. Elige y valida las horas objetivo, llama al modelo, guarda, construye los links y las cabeceras de caché, y convierte los errores en `ErrorResponse`.
- **[core/](service/core/):** el modelo y los productos (numpy y torch). No importa `jadnet` ni toca `data/`.
