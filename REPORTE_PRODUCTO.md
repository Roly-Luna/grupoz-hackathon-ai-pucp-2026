# Reporte del producto · GrupoZ

**Integrantes:** Roly Luna, Cayo Negrón, Andre Quispe
**Producto:** se ejecuta en local con Docker: `./start.sh` levanta los 4 contenedores y la web queda en http://localhost:3000 (pasos en el README).
**Video pitch:** [link-video-pitch](https://drive.google.com/drive/folders/1V-IeofmiwRP97v8xQIZu2li3mTYarhvy?usp=sharing)

---

## 1. ¿Qué modelo o arquitectura usaron?

Un ensamble, **v10b**, de 28 U-Nets residuales con una parte lineal. Cada U-Net (basada en JADNet: GroupNorm, SiLU, autoatención y FiLM con el día del año y la hora) recibe el GFS interpolado a la malla de 3 km en las horas vecinas a la hora objetivo, el relieve, la posición y el GFS completo de 17 × 13 a través de un codificador aparte. Aprende el residuo estandarizado WRF − GFS bilineal de RH, T, U y V. 16 de las redes son estándar y 12 reciben además la "condición inicial" de las 00 UTC, cuando WRF arranca desde el GFS. La parte lineal reúne 3 regresiones kernel, 6 MOS locales por píxel y un MOS que también ve la media y el rango del día. Las 00 UTC salen de un mapa propio por vecindad (`mix8`). La mezcla final es 65 % el promedio de las U-Nets y 35 % la parte lineal (1/3 regresiones kernel y 2/3 MOS).

La pérdida de las U-Nets es el propio *skill score* de la competencia (RMSE de cada variable estandarizada entre el de la climatología, calculado por lote; 5 miembros usan su versión acumulada, `gskill`), con *mixup* y *dropout* contra la memorización. Usamos solo la data oficial y validamos con **cortes temporales hacia adelante**, nunca con un *split* aleatorio. Los dos cortes principales son el cercano (17 al 30 de junio de 2024) y el lejano (1 al 30 de junio, entrenando solo hasta el 14 de mayo). Los modelos finales se entrenaron con todos los datos hasta el 30 de junio de 2024.

| | |
|---|---|
| Arquitectura | 28 U-Nets JADNet residuales (16 estándar + 12 con condición inicial de 00 UTC) + 3 regresiones kernel + 6 MOS locales + 1 MOS de vista diaria + mapa propio de 00 UTC (`mix8`) |
| Parámetros / tamaño de los pesos | ≈ 19.9 a 20.5 M parámetros por U-Net (una de 39.8 M); 577.6 M en total. Pesos: 2.3 GB de U-Nets + 0.8 GB de modelos lineales (≈ 3.1 GB) |
| Score en el leaderboard público | **0.52618** (v10b) |
| Score en tu validación local | 0.513 en el corte cercano y 0.465 en el lejano; 0.484 de media en los 7 cortes (skill score de la competencia, con versiones de v10b entrenadas sin esos días) |
| Tiempo de inferencia (24 horas de pronóstico) y hardware | 9 mapas de 3 km (00 a 24 UTC, cada 3 h): de 6.1 a 7.3 s el modelo completo y unos 2.0 s el modo rápido, solo en CPU (Docker en una laptop Apple Silicon, 4 hilos, sin GPU). De punta a punta, con la llamada HTTP, de 8 a 10 s |

### 1.1 Cómo se arma el ensamble

![Ensamble v10b](docs/images/arq_04_ensamble_v10b.png)

De 03 a 21 UTC la salida es un promedio ponderado de 38 modelos que se equivocan de forma distinta: las U-Nets ponen el detalle del relieve y los modelos lineales ponen estabilidad cuando el clima sale de lo visto (el test es más seco que el entrenamiento). A las 00 UTC, cuando WRF arranca desde el GFS, la salida es 100 % el mapa `mix8`. Al final, la humedad se recorta a 0–100 % y los valores menores de 25 % suben a mitad de camino hacia 25.

| Parte | Modelos | Peso de cada uno | Peso total (03–21 UTC) |
|---|---:|---:|---:|
| U-Nets estándar | 16 | 2.44 % | 39.00 % |
| U-Nets con condición inicial | 12 | 2.17 % | 26.00 % |
| Regresiones kernel | 3 | 3.89 % | 11.67 % |
| MOS locales | 6 | 2.59 % | 15.56 % |
| MOS de vista diaria | 1 | 7.78 % | 7.78 % |
| **Total** | **38** | | **100 %** |
| Mapa `mix8` (solo 00 UTC) | 19 regresiones por píxel | | 100 % de las 00 UTC |

### 1.2 La U-Net (JADNet)

![U-Net JADNet](docs/images/arq_01_unet_jadnet.png)

- **Qué predice:** no el mapa completo, sino la corrección que el relieve le hace al GFS interpolado (WRF − GFS bilineal, estandarizada). Una red recién creada devuelve 0, es decir, "GFS interpolado + corrección media".
- **Codificador y decodificador:** 4 niveles (72×40, 36×20, 18×10 y 9×5) con 64, 128, 128 y 256 canales. Al bajar, 2 ResBlocks por nivel; al subir, 3. Los atajos de la U devuelven el detalle fino al agrandar.
- **Autoatención:** en los dos niveles más chicos (18×10 y 9×5) cada zona "mira" a todas las demás, con 4 cabezas. Sirve para relacionar lo que pasa en la vertiente del Pacífico con lo que pasa en la amazónica.
- **FiLM:** el día del año y la hora (en senos y cosenos) y el GFS completo de 17 × 13 se resumen en un vector de 256 números. Ese vector ajusta la escala (γ) y el desplazamiento (β) de cada canal en los 22 ResBlocks: a las 3 de la madrugada de junio conviene "escuchar" a otros detectores que a las 3 de la tarde de febrero.

### 1.3 Las dos familias de U-Nets y la "condición inicial"

![Familias de U-Nets](docs/images/arq_02_familias_unet.png)

**Condición inicial.** WRF no corre de forma continua: cada día se reinicia a las 00 UTC a partir del GFS de esa hora y desde ahí simula libre hasta el día siguiente. Por eso cada hora de WRF "recuerda" cómo arrancó su día. Las U-Nets con condición inicial reciben, además de las horas vecinas, **el GFS de las 00 UTC del mismo día**. Fue la adición que más aportó al ensamble, y por eso esa familia pesa el 40 % del promedio de U-Nets aunque tiene menos miembros.

Todas comparten la arquitectura de 1.2, *mixup* con otro día real a la misma hora (a no más de 30 días) y, salvo que se indique, la pérdida *skill*. Varían en una sola cosa a la vez, para que se equivoquen distinto.

**U-Nets estándar** (ven t−2 … t+2; 23 canales; 2.44 % del total cada una):

| Modelo | Qué cambia frente a la referencia | Semilla | Épocas | Parámetros |
|---|---|---:|---:|---:|
| `fm30d3` | Referencia: *dropout* 0.3 | 42 | 20 | 19.88 M |
| `fm30d3s7` | Referencia, otra semilla | 7 | 20 | 19.88 M |
| `fm30d3s11` | Referencia, otra semilla | 11 | 20 | 19.88 M |
| `fm30d3s23` | Referencia, otra semilla | 23 | 20 | 19.88 M |
| `fm30d2` | *Dropout* 0.2 | 42 | 18 | 19.88 M |
| `fm30d2tw` | *Dropout* 0.2 y dos torres: una para RH y T, otra para U y V | 42 | 10 | 39.77 M |
| `fm30` | *Dropout* 0.1 | 42 | 13 | 19.88 M |
| `fm30d4` | *Dropout* 0.4 | 42 | 20 | 19.88 M |
| `fm30d4s7` | *Dropout* 0.4, otra semilla | 7 | 20 | 19.88 M |
| `fpos32` | 32 mapas de posición aprendidos como entrada extra | 42 | 13 | 19.98 M |
| `fpix` | Capa final propia de cada píxel | 42 | 16 | 20.51 M |
| `fhw1` | El compañero de *mixup* puede ser de ±1 hora | 42 | 22 | 19.88 M |
| `fhw2` | El compañero de *mixup* puede ser de ±2 horas | 42 | 22 | 19.88 M |
| `fgsk` | Pérdida `gskill` (error acumulado entre lotes) | 42 | 20 | 19.88 M |
| `fgsks7` | Pérdida `gskill`, otra semilla | 7 | 20 | 19.88 M |
| `fmo3` | Predice t−1, t y t+1 a la vez y promedia | 42 | 30 | 19.89 M |

**U-Nets con condición inicial** (ven además el GFS de las 00 UTC del día; 2.17 % del total cada una):

| Modelo | Horas de GFS | Qué cambia | Canales | Semilla | Épocas | Parámetros |
|---|---|---|---:|---:|---:|---:|
| `fic` | t−2 … t+2 | Base con condición inicial | 27 | 42 | 22 | 19.89 M |
| `fics7` | t−2 … t+2 | Otra semilla | 27 | 7 | 22 | 19.89 M |
| `ficgsk` | t−2 … t+2 | Pérdida `gskill` | 27 | 42 | 22 | 19.89 M |
| `ficd4` | t−2 … t+2 | *Dropout* 0.4 | 27 | 42 | 22 | 19.89 M |
| `ficctx` | t±6, t±3, t−2 … t+2 | Contexto ancho | 43 | 42 | 20 | 19.91 M |
| `ficctxs7` | t±6, t±3, t−2 … t+2 | Contexto ancho, otra semilla | 43 | 7 | 20 | 19.91 M |
| `ficctxgsk` | t±6, t±3, t−2 … t+2 | Contexto ancho + `gskill` | 43 | 42 | 20 | 19.91 M |
| `ficctxgsks7` | t±6, t±3, t−2 … t+2 | Contexto ancho + `gskill`, otra semilla | 43 | 7 | 20 | 19.91 M |
| `ficctxder` | t±6, t±3, t−2 … t+2 | + 5 campos derivados del GFS como entrada | 48 | 42 | 27 | 19.91 M |
| `ficctxders7` | t±6, t±3, t−2 … t+2 | + 5 campos derivados, otra semilla | 48 | 7 | 27 | 19.91 M |
| `ficw12` | t±12, t±6, t±3, t±1, t | Contexto de ±12 horas | 43 | 42 | 26 | 19.91 M |
| `ficw12s7` | t±12, t±6, t±3, t±1, t | Contexto de ±12 horas, otra semilla | 43 | 7 | 26 | 19.91 M |

### 1.4 La parte lineal

![Modelos lineales](docs/images/arq_03_lineales.png)

Los modelos lineales no dibujan el detalle tan bien como las redes, pero fuera de lo conocido se portan de forma predecible. Todos predicen la misma corrección WRF − GFS bilineal y antes le restan a cada entrada "lo normal de esa hora", dando más peso a las últimas semanas (memoria de 45 días). Tienen poco freno (*ridge*) a propósito: solos son algo "nerviosos", pero dentro del ensamble aportan señal que las U-Nets no tienen.

**Regresiones kernel** (globales: ven toda la zona resumida; 3.89 % del total cada una). Las tres usan la ventana de 10 × 6 celdas del GFS sobre la zona, en componentes principales, con las 4 variables y 5 campos derivados (gradientes de T, velocidad, U·|U| y divergencia), en las horas t, t±1, t±2, t±4 y t±6. Tienen un kernel por variable y el viento no usa la humedad del GFS.

| Modelo | Freno (respecto a la regresión base `v3pt`) |
|---|---|
| `v3pt3h` | ×0.5 |
| `v3pt3q` | ×0.25 |
| `v3pt3e` | ×0.125 |

**MOS locales** (*Model Output Statistics*: cada píxel aprende su propia regresión con las 4 × 4 celdas del GFS que lo rodean; 2.59 % del total cada uno). Entradas: RH, T, U y V más los 5 campos derivados, sin RH para U y V.

| Modelo | Horas | Qué lo distingue |
|---|---|---|
| `m3a` | t, t±1, t±3 | Base, freno 10 |
| `m3d` | t, t±1, t±3 | Freno 15 |
| `m4l5` | t, t±1, t±3 | Freno 5 |
| `m4dir` | t, t±1, t±3 | `m3a` + "rectificadores" de dirección del viento (cuánto sopla hacia cada uno de 8 rumbos) |
| `m4e` | t, t±1, t±3, t±6 | Freno 10 + rectificadores de dirección |
| `m4all` | t, t±1, t±3, t±6 | `m4e` + coeficientes encogidos hacia los de su grupo de píxeles |

**MOS de vista diaria** (7.78 % del total). Es el mismo estimador por píxel, pero con otra "vista" del GFS: sabe cómo es el día entero.

| Modelo | Entradas por píxel | Columnas | Freno | Horas que predice |
|---|---|---:|---|---|
| `day` | Estado a la hora t (4 × 4 celdas) + media del día (4 × 4) + rango del día, máximo − mínimo (2 × 2) | 144 (RH, T) · 108 (U, V) | ×0.125 del de `m3a` | 01 a 23 UTC |

Solo es peor que el promedio de los 6 MOS en los 7 cortes y, aun así, mejora la mezcla en los 7 (+0.0003 de media): vale porque se equivoca distinto, no porque acierte más.

**Mapa `mix8` de las 00 UTC.** Son 19 regresiones por píxel (8 para RH, 3 para T, 4 para U y 4 para V) ajustadas solo con las 00 UTC del entrenamiento. Usan el GFS de las 00 UTC en las celdas vecinas y, para la humedad, la humedad media del GFS en las 12 horas previas. Se promedian por variable.

## 2. ¿Para quién es y qué problema le resuelve?

Para **el agricultor y la cooperativa de la puna** de la Cordillera Blanca y el Callejón de Huaylas, entre 3500 y 4500 m (papa, quinua, pastos y alpacas). Cada tarde decide algo concreto: **¿protejo esta noche?** Proteger es cubrir los cultivos, regar antes del amanecer o guardar a los animales. Hoy decide con el pronóstico gratuito, que da un solo número cada 27 km, y dentro de esa celda hay valles, laderas y nevados con más de 2000 m de desnivel. En junio de 2024, de cada 100 heladas píxel a píxel (WRF), el GFS avisó de 37, y 74 de cada 100 de sus avisos fueron falsos.

Con Andes 3 km mira **su propio cuadrado de 3 km**. Recibe la probabilidad de helada hora por hora, la hora desde la que hiela y una frase de acción ("Riesgo de helada desde el 08/12 a las 04:00 hora de Lima: prepare la protección antes de esa hora"). Así protege solo el sector que va a helar y lo hace a tiempo. Con nuestro modelo, de cada 100 heladas avisamos de 68, y solo 13 de cada 100 avisos son falsos (versiones del modelo entrenadas sin esas semanas de junio).

## 3. ¿Cuál es la propuesta de valor del producto?

La helada de **esta noche**, en tu parcela de 3 km, con probabilidad y hora límite para actuar, en segundos y gratis. Para quien protegerse le cuesta poco frente a perder la cosecha (costo/pérdida = 0.1), la probabilidad calibrada casi duplica el valor económico de un pronóstico sí/no: **0.572 frente a 0.308**. La regla "cubro si P > 30 %" atrapa el 51 % de las heladas en la franja de 3500 a 4500 m, frente al 35 % del GFS.

## 4. ¿Por qué tu producto es diferente a algo usual?

- **No es un mapa con el pronóstico, es una decisión.** Convierte la temperatura de 3 km en una probabilidad de helada calibrada (σ = 0.80 K, ajustada en un corte y comprobada en otro). De ahí salen la hora límite para actuar y recomendaciones para seis actividades: protección contra heladas, fumigación, secado de cosechas, vuelos de dron, alta montaña y obras al aire libre.
- **Ve lo que el GFS no ve.** En la misma noche la puna hiela y el valle de Huaraz no, y el producto lo dice por separado para cada cuadrado de 3 km.
- **Se le puede preguntar en español.** Un asistente con LLM responde preguntas como "¿va a helar esta noche en Recuay?". Por dentro llama a las herramientas del modelo, así que no inventa números.
- **"¿Y si…?".** El usuario puede bajar la temperatura del GFS, simular una noche más fría o cambiar la humedad y el viento, y ver cómo cambia el área de helada. Así entiende el riesgo, no solo un número.
- **Terreno 3D.** El mapa de 3 km se dibuja sobre el relieve real y se compara con los bloques de 27 km del GFS.

## 5. ¿Cómo usa el producto la salida de tu modelo?

1. **GFS actual.** `model-api` baja de Open-Meteo el GFS de la grilla de 17 × 13 con el `gfs_forecast.py` oficial: 2 días hacia atrás y 5 hacia adelante. Lo guarda en caché y lo renueva cada 3 h. Si Open-Meteo falla, usa la última descarga.
2. **Modelo.** Para el día elegido toma la ventana de 49 horas (de las 12 UTC del día anterior a las 12 UTC del siguiente) y corre **los mismos pesos de la submission v10b**. Salen 9 mapas de 70 × 35 de RH, T, U y V, y cada pronóstico se guarda en Postgres.
3. **Productos sobre los mapas.** Con esos mapas calcula la probabilidad de helada por píxel, las alertas por zona y altura, la serie hora por hora de un sitio, los mapas en imagen y las recomendaciones por actividad con su hora límite. Todo sale de la salida del modelo: sin el modelo no hay producto.
4. **Interfaz web** (React + Three.js). Muestra el terreno 3D, la comparación con el GFS de 27 km, las curvas por sitio, los ajustes "¿Y si…?" y el chat. La opción principal es "Esta noche · GFS de hoy". También se pueden elegir días de julio y agosto de 2024 (el GFS de la competencia) para comparar.
5. **Asistente con LLM (Gemini).** Entiende la pregunta, ubica el lugar y llama a las herramientas del modelo (helada, alertas y recomendaciones). Responde en español sencillo, con la acción y la hora, y guarda cada conversación en Postgres.

Todo corre en 4 contenedores de Docker que se levantan con un solo comando: la web, la API del modelo, la API del asistente y la base de datos.

## 6. Limitaciones y próximos pasos

- **Temporada.** El modelo se entrenó con datos de febrero a junio de 2024 (estación seca y transición). En diciembre, temporada de lluvias, el día del año queda fuera de lo visto: los mapas son plausibles, pero no tenemos verdad para medir su error en esta época.
- **La verdad es WRF, no estaciones de campo,** y solo hay un mes de verdad para las pruebas (junio de 2024). El error crece cuanto más lejos está el día del último día de entrenamiento.
- **Los extremos se suavizan.** En la noche más fría el modelo dio −7.5 °C donde WRF tenía −13.2 °C, y marca algo menos de helada de la que hay (sesgo de frecuencia de 0.77 a 0.82). El **viento** es lo más débil: el error baja 43 %, pero solo reproduce del 39 al 45 % del detalle.
- **Cada 3 horas.** El modelo predice las 00, 03, …, 21 UTC, no cada hora.
- **Próximos pasos:**
  - alertas por WhatsApp o SMS a las 17:00 con la frase de acción;
  - traducción al quechua;
  - un piloto con una cooperativa, con estaciones de campo para medir el error real;
  - reentrenar con datos de la temporada de lluvias.
