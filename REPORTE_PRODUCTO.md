# Reporte del producto · GrupoZ

**Integrantes:** Roly Luna, Cayo Negrón, Andre Quispe, [Nombre 4]
**Producto:** se ejecuta en local con Docker, ver [README](README.md#1-levantar-el-producto-docker) (Andes 3 km, http://localhost:3000)
**Video pitch:** [link]

---

## 1. ¿Qué modelo o arquitectura usaron?

Un ensamble, **v10b**, de 28 U-Nets residuales con una parte lineal. Cada U-Net (basada en JADNet: GroupNorm, SiLU, autoatención y FiLM con el día del año y la hora) recibe el GFS estirado a la malla de 3 km de las horas t−k…t+k, el relieve, la posición y el GFS completo de 17 × 13 por un codificador aparte. Aprende el residuo estandarizado WRF − GFS bilineal de RH, T, U y V. 12 de las 28 redes reciben además la "condición inicial" de las 00 UTC, cuando WRF arranca desde el GFS. La parte lineal reúne 3 regresiones kernel (un kernel por variable), 6 MOS locales por píxel (las 16 celdas de GFS más cercanas) y un MOS que también ve la media y el rango del día. Las 00 UTC salen de un mapa propio por vecindad (`mix8`). La mezcla queda así: 65 % el promedio de las U-Nets y 35 % la parte lineal (1/3 regresiones y 2/3 MOS). La pérdida es el MSE estandarizado por variable, igual que la métrica, con *mixup* y *dropout* contra la memorización. Validamos con **cortes temporales hacia adelante** (7 cortes; los principales son el cercano, del 17 al 30 de junio, y el lejano, del 1 al 30 de junio entrenando solo hasta el 14 de mayo), nunca con un *split* aleatorio. El detalle completo está en [backend/app_model/README.md](backend/app_model/README.md#1-qué-es-y-qué-modelo-lleva-adentro) y [training/README.md](training/README.md#modelos).

| | |
|---|---|
| Arquitectura | 28 U-Nets (JADNet residual con FiLM y atención) + 3 regresiones kernel + 7 MOS + mapa de 00 UTC |
| Parámetros / tamaño de los pesos | ≈ 19.9 M parámetros por U-Net (557 M en total); 2.2 GB de U-Nets + 0.75 GB de modelos lineales |
| Score en el leaderboard público | **0.52618** (v10b, 5 de diciembre de 2026) |
| Score en tu validación local | 0.507 en el corte cercano y 0.458 en el lejano (skill score de la competencia, con validación por corte temporal hacia adelante) |
| Tiempo de inferencia (24 horas de pronóstico) y hardware | 9 mapas de 3 km (00 a 24 UTC, cada 3 h): 5.8 s el modelo completo y 1.8 s el modo rápido, en una CPU de 8 hilos sin GPU. En Docker en una laptop (4 hilos): unos 8 s |

## 2. ¿Para quién es y qué problema le resuelve?

Para **el agricultor y la cooperativa de la puna** de la Cordillera Blanca y el Callejón de Huaylas (papa, quinua, pastos y alpacas, entre 3500 y 4500 m). Su decisión de cada tarde es concreta: **¿protejo esta noche?** Protegerse es cubrir, regar antes del amanecer o guardar a los animales. Hoy decide con el pronóstico gratuito, que da un solo número cada 27 km. Dentro de esa celda hay valles, laderas y nevados con más de 2000 m de desnivel. En junio de 2024, de cada 100 heladas píxel a píxel (WRF), el GFS avisó de 37, y 74 de cada 100 de sus avisos fueron falsos.

Con Andes 3 km mira **su propio cuadradito de 3 km**. Recibe la probabilidad de helada hora por hora, la hora a partir de la cual hiela y una frase de acción ("Riesgo de helada desde el 08/12 a las 04:00 hora de Lima: prepare la protección antes de esa hora"). Así puede proteger solo el sector que va a helar, y hacerlo antes de esa hora. Con nuestro modelo, de cada 100 heladas avisamos de 68, y solo 13 de cada 100 avisos son falsos (versiones del modelo entrenadas sin esas semanas de junio).

## 3. ¿Cuál es la propuesta de valor del producto?

La helada de **esta noche**, en tu parcela de 3 km, con probabilidad y hora límite para actuar, en segundos y gratis. Para quien protegerse le sale barato frente a perder la cosecha (costo/pérdida = 0.1), la probabilidad calibrada casi duplica el valor económico del pronóstico sí/no: **0.572 frente a 0.308**. La regla "cubro si P > 30 %" atrapa el 51 % de las heladas en la franja de 3500 a 4500 m, frente al 35 % del GFS ([docs/presentation/04_probabilidad_helada](docs/presentation/04_probabilidad_helada/README.md)).

## 4. ¿Por qué tu producto es diferente a algo usual?

- **No es un mapa con el pronóstico**: es una decisión. El producto convierte la temperatura de 3 km en una probabilidad de helada calibrada (σ = 0.80 K, ajustada en un corte y comprobada en otro). De ahí salen la hora límite para actuar y una recomendación por actividad: protección contra heladas, fumigación, secado de cosechas, vuelos de dron, alta montaña y obras.
- **Ve lo que el GFS no ve**: en la misma noche, la puna hiela y el valle de Huaraz no. El producto lo dice por separado, para cada cuadradito.
- **Se puede preguntar en español**: un asistente con LLM responde "¿va a helar esta noche en Recuay?". Por dentro llama a las herramientas del modelo y no inventa números.
- **"¿Y si…?"**: el usuario puede enfriar 3 °C la noche del GFS y ver cuánto se agranda el área de helada. Así ve el riesgo, no solo un número.
- **Terreno 3D**: el mapa de 3 km se dibuja sobre el relieve real y se compara, deslizando la vista, con los bloques de 27 km del GFS.

## 5. ¿Cómo usa el producto la salida de tu modelo?

1. **GFS actual.** `model-api` baja de Open-Meteo el GFS de la grilla de 17 × 13 con el `gfs_forecast.py` oficial: 2 días hacia atrás y 5 hacia adelante. Lo guarda en caché en disco y lo renueva cada 3 h. Si Open-Meteo falla, sirve la última descarga marcada como "en caché" (`GET /v1/gfs/latest`).
2. **Modelo.** Para el día elegido toma la ventana de 49 horas (de las 12 UTC del día anterior a las 12 UTC del siguiente) y corre **los mismos pesos de la submission v10b** (`POST /v1/forecasts` o `POST /v1/forecasts/live`). Salen 9 mapas de 70 × 35 de RH, T, U y V. Cada pronóstico se guarda en Postgres.
3. **Productos sobre los mapas.** Probabilidad de helada por píxel (`/frost`, `frost.png`), alertas por área y altura (`/alerts`), serie por sitio (`/point`), mapas PNG y recomendaciones por actividad con la hora límite (`/recommendations`). Todos se calculan sobre la salida del modelo: sin el modelo no hay producto.
4. **Interfaz web** (React + Three.js): terreno 3D, comparación con el GFS de 27 km, curvas por sitio, "¿Y si…?" y el chat.
5. **Asistente (LLM, Gemini)**: entiende la pregunta, ubica el lugar y llama a las herramientas del modelo (helada, alertas, recomendaciones). Responde en español sencillo con la acción y la hora.

También se pueden elegir días de julio y agosto de 2024 (el GFS de la competencia). Sirven para comparar, pero el uso normal es el pronóstico de hoy.

## 6. Limitaciones y próximos pasos

- **Temporada.** El modelo se entrenó con febrero a junio de 2024 (estación seca y transición). En diciembre, temporada de lluvias, el día del año queda fuera de lo visto: los mapas son plausibles, pero no tenemos verdad para medir su error en esta época.
- **La verdad es WRF**, no estaciones de campo, y solo hay un mes de verdad para las pruebas (junio de 2024). El error crece cuanto más lejos está el día del último entrenamiento.
- **Los extremos se suavizan**: en la noche más fría el modelo dio −7.5 °C donde WRF tenía −13.2 °C, y marca algo menos helada de la que hay (sesgo de frecuencia de 0.77 a 0.82). El **viento** es lo más débil: el error baja 43 %, pero solo pone bien del 39 al 45 % del detalle.
- **Cada 3 horas**: el modelo predice las 00, 03, …, 21 UTC, no cada hora.
- **Próximos pasos**: alertas por WhatsApp o SMS a las 17:00 con la frase de acción, traducción al quechua, un piloto con una cooperativa y estaciones de campo para medir el error real, y reentrenar con datos de la temporada de lluvias.
