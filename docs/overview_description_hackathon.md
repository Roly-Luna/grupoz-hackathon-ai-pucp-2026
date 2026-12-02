# Hackathon IA PUCP - 2026
**Primera hackathon organizada en conjunto por DSC PUCP × GRUPO IA PUCP**

* **Inicio:** Hace 2 días
* **Cierre:** Faltan 13 días

---

## Overview

Entrena un modelo de IA que convierta el pronóstico global del clima (~27 km) en mapas de alta resolución (3 km) de humedad, temperatura y viento para la Cordillera Blanca, Áncash. Esta competencia es el componente de modelo de la **Hackathon IA PUCP 2026**; las reglas generales del evento, el componente de producto, la final y los premios están en las bases oficiales: `[LINK]`

---

## Description

En la Cordillera Blanca, a la misma hora, puede haber hasta 20 °C de diferencia entre un valle y un nevado. Pero los pronósticos globales ven la sierra en celdas de ~27 km: un solo número para un valle, una puna y un nevado.

Los modelos físicos regionales, como **WRF**, sí bajan a 3 km y capturan el relieve real, pero necesitan horas de cómputo y especialistas para correrlos.

* **Tu tarea:** A partir del pronóstico global GFS (grilla de $17 \times 13$ a ~27 km), predecir lo que calcularía el modelo físico WRF en una grilla de $70 \times 35$ a 3 km, para 4 variables: humedad relativa, temperatura y las dos componentes del viento. Tienes además el relieve de la zona (DEM).
* **Sin barreras técnicas previas:** La data proviene de un proyecto real de investigación de la PUCP (Grupo IA-PUCP). No necesitas saber meteorología: en la pestaña *Data* está todo explicado, y en *Code* hay un *starter notebook* que te lleva de cero a tu primera submission.

Esta competencia es la mitad del reto. La otra mitad es el **producto**: llevar tu modelo a un aplicativo que use el pronóstico real y le entregue algo útil a un usuario concreto. Las reglas del producto, los entregables, la evaluación general y los premios están en las bases oficiales de la Hackathon IA PUCP 2026.

> **Lleva tu modelo más allá de la métrica.**
>
> **Organizan:** DSC PUCP × Grupo de Inteligencia Artificial PUCP (IA-PUCP).

---

## Evaluation

### Métrica: *skill score* respecto a la climatología

Para cada variable ($RH$, $T$, $U$ y $V$) se calcula el RMSE de tus predicciones sobre todos los píxeles y horas evaluadas, y se divide entre el RMSE de la climatología (predecir, para cada píxel, el promedio histórico de esa hora del día). El score es $1$ menos el promedio de los 4 cocientes:

$$\text{score} = 1 - \frac{\frac{\text{RMSE}_{RH}}{25.360} + \frac{\text{RMSE}_{T}}{2.0652} + \frac{\text{RMSE}_{U}}{2.6776} + \frac{\text{RMSE}_{V}}{2.0876}}{4}$$

* **Mayor es mejor.**
* `0.0` = igual que la climatología. Un score negativo es peor que la climatología.
* `0.3` = 30% menos error que la climatología.
* `1.0` = predicción perfecta.
* Las 4 variables pesan lo mismo, aunque tengan unidades distintas.

### Horas evaluadas y leaderboards

El conjunto de *test* cubre del **2 de julio al 4 de agosto de 2024**. Se evalúan las horas `00`, `03`, `06`, `09`, `12`, `15`, `18` y `21` UTC de cada día.

* **Leaderboard público:** ~30% de los días del test, visible durante la competencia.
* **Leaderboard privado:** el ~70% restante. Se revela al cierre y es el resultado final de este componente.

Puedes enviar hasta **5 submissions por día** y, al cierre, elegir **2 como finales**. No optimices solo para el leaderboard público.

### Formato de la submission

Un archivo CSV con una fila por píxel de cada hora evaluada (**646,800 filas + encabezado**):

```csv
id,RH,T,U,V
2024070200_00_00,82.66,293.21,-0.21,3.44
2024070200_00_01,79.86,293.20,0.05,3.13
```

* `id = YYYYMMDDHH_fila_columna`, con la hora en UTC. Fila `0` = sur, columna `0` = oeste, igual que en el array `Y`.
* **Unidades:** `RH` en %, `T` en Kelvin, `U` y `V` en m/s.
* Usa `sample_submission.csv` como plantilla: tiene todos los `ids` en orden.
* El archivo pesa ~30 MB. Puedes subirlo comprimido en `.zip`.

### Referencias

| Modelo | Score (test completo) |
| :--- | :--- |
| Climatología (`sample_submission.csv`) | `0.000` |
| Baseline del *starter notebook* | `~0.40` |
| Predicción perfecta | `1.000` |

---