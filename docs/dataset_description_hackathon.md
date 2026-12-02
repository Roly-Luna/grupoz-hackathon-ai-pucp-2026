# Dataset Description · Hackathon IA PUCP - 2026

Esta página describe los archivos de la competencia, su formato y qué tienes que predecir. Si es tu primera vez con datos de clima, léela completa: en 10 minutos vas a entender todo lo necesario. El *starter notebook* (pestaña *Code*) implementa todo lo descrito aquí.

## ¿Qué estás prediciendo?

Para cada hora del periodo de *test*, tienes el pronóstico global GFS sobre la zona (una grilla gruesa de $17 \times 13$ celdas de $\sim 27\text{ km}$). Tu modelo debe predecir lo que calculó el modelo físico regional WRF para esa misma hora, en una grilla fina de $70 \times 35$ celdas de $3\text{ km}$, para 4 variables: humedad relativa, temperatura y las dos componentes del viento. Tienes además el relieve de la zona (DEM).

En otras palabras: entra una "imagen" borrosa de $17 \times 13 \times 4$ y debe salir una "imagen" nítida de $70 \times 35 \times 4$. En visión por computadora, esto se parece a un problema de super-resolución, pero con física de por medio: **el relieve manda**.

## Glosario

| Término | Significado |
| :--- | :--- |
| **GFS** | *Global Forecast System*. Pronóstico global de NOAA (EE. UU.): gratuito, se actualiza cada 6 horas, resolución $\sim 27\text{ km}$. |
| **WRF** | *Weather Research and Forecasting*. Modelo físico regional que simula la atmósfera a alta resolución. Preciso pero costoso: horas de cómputo. |
| **DEM** | *Digital Elevation Model*. Mapa de la altura del terreno. |
| **Downscaling** | Llevar datos de clima de baja resolución a alta resolución. Es lo que hace tu modelo. |
| **Climatología** | El promedio histórico de cada píxel a cada hora del día. Es la referencia de la métrica ($\text{score} = 0.0$ como línea base). |
| **UTC** | Hora universal coordinada ($\text{Perú} = \text{UTC} - 5$). |
| **RH, T, U, V** | Humedad relativa, temperatura y componentes este-oeste y norte-sur del viento. |

## Archivos

El conjunto de datos pesa **137.32 MB** en total (4 archivos en formato `.npz` y `.csv`, bajo licencia `CC BY-NC-SA 4.0`):

| Archivo | Tamaño | Contenido |
| :--- | :--- | :--- |
| `train.npz` | $\sim 110\text{ MB}$ | *Input* GFS + *target* WRF de 2,935 horas (18 feb – 30 jun 2024). |
| `test.npz` | $\sim 1.4\text{ MB}$ | Solo *input* GFS de 792 horas (2 jul – 4 ago 2024). El *target* es lo que predices. |
| `static.npz` | $\sim 10\text{ KB}$ | Relieve (DEM) y coordenadas de ambas grillas. No cambia en el tiempo. |
| `sample_submission.csv` | $\sim 26.35\text{ MB}$ | Formato exacto de envío (646,800 filas), lleno con la climatología. |

### Carga de datos

Los `.npz` son archivos comprimidos de NumPy y se cargan de la siguiente manera:

```python
import numpy as np

tr = np.load('train.npz')
X_train = tr['X']       # (2935, 17, 13, 4)  float32 · input GFS
Y_train = tr['Y']       # (2935, 70, 35, 4)  float32 · target WRF
t_train = tr['times']   # (2935,)            str     · 'YYYYMMDDHH' en UTC

te = np.load('test.npz')
X_test = te['X']        # (792, 17, 13, 4)   float32
t_test = te['times']    # (792,)

st = np.load('static.npz')
dem = st['dem']                                       # (70, 35) elevación en metros
wrf_lats, wrf_lons = st['wrf_lats'], st['wrf_lons']   # (70,), (35,)
gfs_lats, gfs_lons = st['gfs_lats'], st['gfs_lons']   # (17,), (13,)
vars_ = st['vars']                                    # ['RH', 'T', 'U', 'V']
```

### Contenido de cada array

* **`train.npz`**
  * `X` `(horas, 17, 13, 4)`: pronóstico GFS. Una "foto" por hora de la zona y sus alrededores.
  * `Y` `(horas, 70, 35, 4)`: salida del modelo WRF para la misma hora. Es el *target*.
  * `times` `(horas,)`: hora de cada fila, en formato `YYYYMMDDHH` y en UTC. Ejemplo: `'2024050118'` = 1 de mayo de 2024, 18:00 UTC (1:00 p. m. en Perú). Para cada índice `i`, `X[i]`, `Y[i]` y `times[i]` corresponden a la misma hora.
* **`test.npz`**
  * `X` y `times`, con el mismo formato que en `train`. No incluye `Y`.
* **`static.npz`**
  * `dem` `(70, 35)`: elevación del terreno en metros, en la misma grilla que `Y`. Va de $\sim 115\text{ m}$ (costa y valles bajos) a $\sim 5,780\text{ m}$ (nevados de la Cordillera Blanca). Es probablemente el *input* más importante después del GFS: la temperatura baja $\sim 4\text{ °C}$ por cada $1,000\text{ m}$ de altura.
  * `wrf_lats`, `wrf_lons`: latitud y longitud de las filas y columnas de la grilla WRF (aproximadas, como grilla regular).
  * `gfs_lats`, `gfs_lons`: latitud y longitud de las filas y columnas de la grilla GFS.
  * `vars`: nombres de las 4 variables, en orden.

## Variables

El último eje de `X` y `Y` contiene siempre las 4 variables en este orden:

| Índice | Variable | Descripción | Unidad | Rango típico en `Y` |
| :---: | :---: | :--- | :--- | :--- |
| `0` | `RH` | Humedad relativa a $2\text{ m}$ del suelo | $\%$ ($0\text{–}100$) | $17 \text{ – } 100$ |
| `1` | `T` | Temperatura a $2\text{ m}$ del suelo | Kelvin ($\text{°C} = \text{K} - 273.15$) | $272 \text{ – } 296\text{ K}$ ($-1\text{ a }23\text{ °C}$) |
| `2` | `U` | Viento a $10\text{ m}$, componente oeste $\rightarrow$ este | $\text{m/s}$ (positivo = hacia el este) | $-8.5 \text{ a } 6.8$ |
| `3` | `V` | Viento a $10\text{ m}$, componente sur $\rightarrow$ norte | $\text{m/s}$ (positivo = hacia el norte) | $-7.5 \text{ a } 6.1$ |

* Los rangos típicos corresponden a los percentiles 1–99.
* La magnitud de la velocidad del viento se calcula como $\sqrt{U^2 + V^2}$.

## Las dos grillas

| Característica | Input GFS (`X`) | Target WRF (`Y`) y DEM |
| :--- | :--- | :--- |
| **Tamaño** | $17\text{ filas} \times 13\text{ columnas}$ | $70\text{ filas} \times 35\text{ columnas}$ |
| **Resolución** | $0.25^\circ$ ($\sim 27\text{ km}$) | $3\text{ km}$ |
| **Latitud** | $-7.25$ a $-11.25$ | $-10.26$ a $-8.40$ |
| **Longitud** | $-79.00$ a $-76.00$ | $-78.03$ a $-77.10$ |
| **Fila 0** | Norte | Sur |
| **Columna 0** | Oeste | Oeste |

> **⚠️ Atención con la orientación:** En `X` la fila `0` es el **norte**, pero en `Y` y en `dem` la fila `0` es el **sur**. Para graficar `Y` o `dem` con el norte arriba, usa `np.flipud(...)`.

La grilla GFS cubre un área más grande que la WRF: incluye $\sim 1^\circ$ de margen alrededor (costa, Amazonía), porque el clima de la zona depende de lo que pasa en sus alrededores. La zona WRF queda aproximadamente en el centro de la grilla GFS. Con las coordenadas de `static.npz` puedes ubicar exactamente cada celda WRF dentro de la grilla GFS.

## Tiempo y Validación

* **Zona horaria:** Todas las horas están en UTC ($\text{Hora de Perú} = \text{UTC} - 5$). El ciclo diario es marcado: la temperatura mínima suele darse alrededor de las `11 UTC` (6:00 a. m.) y la máxima alrededor de las `19 UTC` (2:00 p. m.).
* **Huecos en la serie:** La data es horaria pero tiene discontinuidades (por ejemplo: 21–25 de marzo, 24–27 de abril, 31 de mayo, 22 de junio, 1 de julio, 31 de julio y algunas horas sueltas). Revisa `times` antes de asumir que dos filas seguidas están a 1 hora de distancia.
* **Sugerencia temporal:** Usa las horas $t-2$, $t-1$ y $t$ del GFS para predecir el WRF en $t$. Si falta una hora previa, repite la más cercana disponible.
* **Estrategia de validación:** Usa un corte temporal (por ejemplo, las últimas dos semanas de junio). **No uses un split aleatorio:** horas consecutivas son casi idénticas y obtendrías una validación demasiado optimista.

## Archivo de submission

`sample_submission.csv` tiene el formato exacto esperado, con una fila por píxel de cada hora evaluada:

```csv
id,RH,T,U,V
2024070200_00_00,82.66,293.21,-0.21,3.44
2024070200_00_01,79.86,293.20,0.05,3.13
```

* `id = YYYYMMDDHH_fila_columna`: la hora está en UTC; `fila` va de `00` a `69` (`00` = sur) y `columna` de `00` a `34` (`00` = oeste), coincidiendo con los índices de `Y`.
* **Horas evaluadas:** Solo se evalúan las horas `00`, `03`, `06`, `09`, `12`, `15`, `18` y `21` UTC del test ($264\text{ horas} \times 2,450\text{ píxeles} = 646,800\text{ filas}$). Sin embargo, `test.npz` incluye todas las horas para que puedas usarlas como contexto ($t-1$, $t-2$).
* **Unidades:** Deben coincidir con `Y` (`RH` en $\%$, `T` en Kelvin, `U` y `V` en $\text{m/s}$).

## Fuentes y Uso de la data

### Fuentes

* **Target (WRF):** Simulaciones del modelo WRF v4.5 del proyecto AIRE-ANDINO (PUCP), dominio de $3\text{ km}$ sobre la Cordillera Blanca.
* **Input (GFS):** Pronóstico GFS de NOAA, obtenido mediante Open-Meteo.
* **Relieve:** SRTM de NASA ($30\text{ m}$), promediado a la grilla de $3\text{ km}$.
* La organización revisó la data y eliminó 7 horas del WRF que estaban duplicadas.

### Uso de la data

La data se entrega únicamente para esta competencia y con fines académicos no comerciales (licencia `CC BY-NC-SA 4.0`). No está permitido redistribuirla. Para el reto de Kaggle solo se puede usar esta data, tanto para entrenar como para predecir.

### Cómo citar

Si usas esta data fuera de la competencia (por ejemplo, en un paper o tesis), cita:

> Carhuancho, C., Villanueva, E., Yarlequé, C., Principe, R. E., & Castromonte, M. (2025). Generating high-resolution climate data in the Andes using artificial intelligence: A lightweight alternative to the WRF model. *Artificial Intelligence in Geosciences*, 6, 100143. https://doi.org/10.1016/j.aiig.2025.100143

Para citar la competencia:

```text
DSC PUCP and Grupo de Inteligencia Artificial PUCP. Hackathon IA PUCP - 2026. https://www.kaggle.com/competitions/hackathon-ia-pucp-2026, 2026. Kaggle.
```