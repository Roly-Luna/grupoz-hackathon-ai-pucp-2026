# 4. Probabilidad de helada: decidir con un porcentaje, no con un número

> Una noche de helada puede quemar una cosecha. Pero un pronóstico que dice "mañana 1 °C" no le dice al agricultor si debe cubrir el cultivo. **"Hay 40 % de probabilidad de helada en tu parcela"** sí se lo dice.

Cada número de este README sale de un script y de su log:

- Scripts del análisis (no incluidos en este repositorio): `prob_common.py`, `prob_01_fit_eval.py` (ajuste y verificación) y `prob_02_figures.py` (figuras y tabla de decisión). El σ resultante lo usa la API desde [backend/app_model/artifacts/frost_sigma.json](../../../backend/app_model/artifacts/frost_sigma.json).
- Logs y tablas: [`logs/decision_table.md`](logs/decision_table.md) y [`logs/examples.json`](logs/examples.json). Los logs completos del ajuste y las tablas CSV que se citan abajo no se incluyen en este repositorio.
- Resultado para la API: [`frost_sigma.json`](frost_sigma.json).

**Datos.** Son los dos cortes de validación "hacia adelante" del modelo v10b (el de Kaggle 0.52618), con la verdad WRF. Son horas que los modelos no vieron al entrenar. No es el test de Kaggle.

| Corte | Días que se pronostican | Fotogramas (cada 3 h) | Para qué se usa |
|---|---|---|---|
| Cercano (`near`) | 17–30 jun 2024 (13 días) | 104 | **Ajustar** σ |
| Lejano (`far`) | 1–30 jun 2024 (29 días) | 232 | **Probar** (nunca se usó para ajustar) |

Los dos cortes comparten los días 17–30 de junio: la verdad es la misma, pero los pronósticos no, porque el modelo del corte lejano entrenó solo con datos hasta mediados de mayo. Por eso también damos los resultados del lejano **solo con los días 1–16 de junio**, que el corte cercano no tiene.

"Noche" = 00, 03, 06, 09 y 12 UTC, es decir 19:00, 22:00, 01:00, 04:00 y 07:00 hora de Perú. **Helada** = T < 0 °C; **riesgo de helada** = T < 2 °C (los mismos umbrales que ya usa la API).

---

## 1. Por qué una probabilidad y no un solo número

El agricultor decide **sí o no**: cubro el cultivo, riego, guardo el ganado. Proteger cuesta algo (C: plástico, mano de obra, una noche sin dormir). No proteger y que hiele cuesta mucho más (L: la cosecha).

La regla de costo/pérdida es simple: **conviene proteger cuando la probabilidad de helada supera C/L.**

- Si cubrir cuesta poco frente a lo que se pierde (C/L = 0.1), conviene cubrir desde 10 %.
- Si cubrir es caro (C/L = 0.5), solo conviene desde 50 %.

Un pronóstico de un solo número ("1 °C") equivale a decir 0 % o 100 %. Obliga a todos a usar la misma regla, aunque sus costos sean distintos. Con un porcentaje, cada usuario aplica su propio umbral.

## 2. Dónde hiela en junio (verdad WRF)

En estos cortes la helada se concentra en la altura (corte lejano, noches; `logs/truth_frost_by_band.csv`):

| Altura | Horas-píxel con T < 0 °C | Con T < 2 °C |
|---|---|---|
| bajo 3000 m | 0.00 % | 0.00–0.01 % |
| 3000–3500 m | 0.01 % | 0.42 % |
| 3500–4000 m | 0.09 % | 3.46 % |
| 4000–4500 m | 3.13 % | 26.55 % |
| 4500–5000 m | 20.11 % | 61.33 % |
| sobre 5000 m | 60.03 % | 79.10 % |

Por eso, además de todo el dominio (los 2450 píxeles, que es lo que sirve la API), medimos una **franja de 3500 a 4500 m** (1105 píxeles): la zona alta de cultivos y pastoreo. Más arriba hay sobre todo roca y nieve, donde acertar la helada es fácil.

## 3. Dos formas de convertir el pronóstico en probabilidad

**(A) Fracción de miembros.** El ensamble tiene 16 U-Nets. Para cada una se arma su temperatura final con la receta de v10b (0.65 × U-Net + 0.35 × parte lineal) y se cuenta qué fracción queda bajo el umbral. Es la idea clásica del "ensamble de pronósticos".

**(B) Gaussiana calibrada.** Se toma la temperatura de v10b y se le pone una "campana" de error de ancho σ:

> **P(T < umbral) = Φ((umbral − T_v10b) / σ)**, con Φ la curva normal acumulada.

Mientras más cerca del umbral está la temperatura pronosticada, más se acerca la probabilidad a 50 %. Mientras más lejos, más se acerca a 0 % o a 100 %.

### La fracción de miembros es demasiado segura de sí misma

Las 16 U-Nets se parecen demasiado entre sí. Su dispersión es mucho menor que el error real (log, sección `[members]`):

| Corte, noches | Dispersión media de los 16 miembros | Error real de v10b (RMSE) | Cociente |
|---|---|---|---|
| Cercano | 0.106 K | 0.757 K | 0.14 |
| Lejano | 0.175 K | 0.941 K | 0.19 |

La dispersión es solo el 14–19 % del error. Por eso casi siempre las 16 coinciden y la probabilidad sale 0 % o 100 %.

### Cómo se eligió σ

- Se probaron valores de σ de 0.10 a 4.00 K (cada 0.01 K) y se tomó el que da el menor puntaje de Brier en el corte cercano. Se cuentan juntos los dos umbrales (0 y 2 °C) y los 2450 píxeles a todas las horas.
- También se probaron variantes más ricas: un σ para la noche y otro para el día, uno por hora UTC y uno por franja de altura. Antes de mirar el corte lejano fijamos una regla: una variante solo se usa si mejora el Brier en **al menos 2 %**, en validación cruzada por días alternos dentro del corte cercano.
- Ninguna llegó: noche/día mejora 0.30 %, por hora 0.83 % y por altura 0.64 % (`logs/sigma_layouts.csv`). **Queda un solo σ = 0.80 K.**

![Brier según σ](img/brier_vs_sigma.png)

Lo honesto: el corte lejano habría preferido **σ = 1.03 K**. Los días más alejados del entrenamiento tienen más error, así que en el lejano 0.80 K queda algo angosto. Ajustado por umbral, el cercano da 0.88 K para 0 °C y 0.76 K para 2 °C.

## 4. Resultados en el corte lejano (prueba)

**Puntaje de Brier:** el error cuadrático medio de la probabilidad. Más bajo es mejor. **BSS** (Brier skill score) = 1 − Brier / Brier de referencia: 0 es igual a la referencia y 1 es perfecto. **AUC:** qué tan bien ordena los casos con helada por encima de los casos sin helada (0.5 = azar, 1 = perfecto).

Las referencias:

- **Climatología:** la frecuencia promedio de helada del propio conjunto, la misma cifra para todos los casos.
- **GFS sí/no:** 100 % si el GFS interpolado marca T bajo el umbral y 0 % si no.
- **v10b sí/no:** lo mismo con la temperatura de v10b.

### Todo el dominio, noches (355 250 casos píxel-hora)

| Umbral | Método | Brier | BSS vs climatología | BSS vs v10b sí/no | BSS vs GFS sí/no | AUC |
|---|---|---|---|---|---|---|
| 0 °C (base 4.46 %) | **Gaussiana σ = 0.80** | **0.0202** | **+0.527** | **+0.259** | **+0.774** | **0.982** |
| | Fracción de 16 U-Nets | 0.0243 | +0.429 | +0.107 | +0.728 | 0.847 |
| | v10b sí/no | 0.0273 | +0.361 | 0 | +0.695 | 0.792 |
| | GFS sí/no | 0.0894 | −1.096 | −2.279 | 0 | 0.632 |
| 2 °C (base 16.66 %) | **Gaussiana σ = 0.80** | **0.0366** | **+0.737** | **+0.301** | **+0.793** | **0.988** |
| | Fracción de 16 U-Nets | 0.0459 | +0.670 | +0.123 | +0.740 | 0.914 |
| | v10b sí/no | 0.0523 | +0.623 | 0 | +0.703 | 0.870 |
| | GFS sí/no | 0.1763 | −0.270 | −2.373 | 0 | 0.697 |

Intervalos de 95 % (remuestreo por días, 29 días; `logs/metrics_boot.csv`), a 0 °C:

- Gaussiana frente a climatología: +0.484 a +0.569.
- Gaussiana frente a v10b sí/no: +0.243 a +0.273.
- Gaussiana frente a la fracción de miembros: +0.156 a +0.184. **La gaussiana gana en todos los remuestreos plausibles.**

Solo con los días independientes (1–16 jun), la gaussiana da a 0 °C un BSS de +0.523 frente a la climatología y de +0.264 frente a v10b sí/no (AUC 0.986). A 2 °C da +0.736 y +0.299. Es prácticamente lo mismo que con el mes completo.

### Franja de 3500–4500 m, noches (160 225 casos)

| Umbral | Método | Brier | BSS vs climatología | BSS vs v10b sí/no | BSS vs GFS sí/no | AUC |
|---|---|---|---|---|---|---|
| 0 °C (base 1.93 %) | **Gaussiana** | **0.0159** | **+0.163** (IC +0.089 a +0.221) | **+0.195** | **+0.830** | **0.957** |
| | Fracción de 16 U-Nets | 0.0182 | +0.041 (IC −0.041 a +0.105) | +0.077 | +0.805 | 0.684 |
| | v10b sí/no | 0.0197 | −0.040 | 0 | +0.789 | 0.626 |
| 2 °C (base 17.44 %) | **Gaussiana** | **0.0631** | **+0.562** | **+0.305** | **+0.733** | **0.964** |

En la franja, la helada a 0 °C es rara (1.93 %) y difícil. El "sí/no" de v10b es **peor que la climatología** (−0.040), mientras que la gaussiana sí la supera (+0.163). En los días independientes, esa ventaja frente a la climatología baja a +0.075.

### Fiabilidad: cuando dice X %, ¿hiela X % de las veces?

![Fiabilidad, todo el dominio](img/fiabilidad_dominio.png)

- **Gaussiana a 0 °C, todo el dominio:** bien calibrada. Cuando dice 30–40 %, hiela 34 % de las veces; cuando dice 50–60 %, hiela 49 %; cuando dice 90–100 % (media 97 %), hiela 92 %.
- **Gaussiana a 2 °C:** se queda **corta**. Cuando dice 25 %, el riesgo ocurre 45 % de las veces; cuando dice 45 %, ocurre 65 %. La causa es que v10b es un poco cálido de noche en el corte lejano (+0.20 a +0.37 K según la altura, `logs/truth_frost_by_band.csv`).
- **Fracción de miembros:** es demasiado segura. Cuando dice 99 % (9892 casos), hiela 81 %. Cuando dice 0–10 %, igual se le escapan 5121 heladas, frente a 2237 con la gaussiana.

![Fiabilidad, franja de 3500–4500 m](img/fiabilidad_franja.png)

En la franja de 3500–4500 m, la gaussiana a 0 °C **exagera** las probabilidades altas: cuando dice 50–60 % hiela 34 %, y cuando dice 80–90 %, 57 %. A 2 °C se queda corta, igual que en todo el dominio. **Un mismo σ no corrige un sesgo que cambia con la altura.**

### Nitidez: ¿se anima a decir valores intermedios?

![Nitidez](img/nitidez.png)

La gaussiana da probabilidades intermedias (entre 5 % y 95 %) en el 8.34 % de los casos a 0 °C. La fracción de miembros, solo en el 2.38 %. A 2 °C son 17.17 % y 4.90 %. Esos valores intermedios son justo los que permiten decidir según el costo.

### Una referencia que no le ganamos

Probamos además una referencia mucho más exigente: la frecuencia de helada **de cada píxel a cada hora en ese mismo mes**, calculada con la propia verdad. Es un "oráculo": en la práctica nadie la conoce de antemano, porque haría falta tener años de WRF. Frente a ella, la gaussiana pierde a 0 °C (BSS −0.136, IC −0.234 a −0.044, todo el dominio de noche) y empata a 2 °C (−0.024, IC −0.146 a +0.086).

La lectura es que en junio, la estación seca, la helada de cada píxel depende sobre todo de su altura y cambia poco de un día a otro. Una climatología WRF por píxel, si existiera, sería una base fuerte para mezclar con el pronóstico. Queda como trabajo futuro.

## 5. Método recomendado: gaussiana con σ = 0.80 K

Tiene mejor Brier, AUC y nitidez que la fracción de miembros en las dos poblaciones y los dos umbrales. También es más simple: solo necesita el mapa de T que la API ya guarda.

```json
{"method": "gaussian", "layout": "single", "sigma_k": {"all": 0.8},
 "formula": "p = Phi((thr_c - T_c) / sigma_k)", "fitted_on": "near", "checked_on": "far"}
```

(Extracto de [`frost_sigma.json`](frost_sigma.json); el archivo completo trae cómo se ajustó y las métricas del corte lejano.)

## 6. Ejemplos

### Mapa de una noche de helada típica (24/06, 04:00 hora de Perú)

Regla de elección: entre las madrugadas de 09 y 12 UTC del corte lejano con al menos 20 píxeles helados en la franja (hay 32 de 58), la del Brier **mediano**. No es la mejor noche ni la peor.

![Mapa, noche típica](img/mapa_helada_tipica.png)

En la franja de 3500–4500 m, WRF tiene **66 píxeles helados**:

- El GFS de 27 km marca helada en 271 píxeles de la franja, pero solo acierta 21.
- v10b sí/no marca 26.
- La gaussiana pone P ≥ 10 % en 55 de los 66 píxeles helados y P(T < 2 °C) ≥ 30 % en los 66.
- La P media de helada es 0.324 en los píxeles que helaron y 0.025 en los que no.

### El caso difícil: la madrugada con más helada (19/06, 07:00)

![Mapa, caso difícil](img/mapa_helada_mas_fria.png)

WRF tiene **132 píxeles helados** en la franja.

- v10b, demasiado cálido esa noche, marca solo 1.
- La gaussiana pone P(T < 0 °C) ≥ 30 % en apenas 4 de ellos (≥ 10 % en 31).
- La probabilidad de **riesgo**, P(T < 2 °C) ≥ 30 %, sí señala 120 de los 132, con 223 píxeles marcados en total.
- El GFS marca 163 píxeles y acierta 34.

Este caso muestra el límite real del método: si el pronóstico central se equivoca por 2–3 K, una campana de 0.8 K no alcanza.

### Un sitio de altura hora por hora (píxel a 4372 m, 16–20 jun)

Es el sitio de ejemplo de la API (`lat=-9.86, lon=-77.514`). Los píxeles de Recuay, Cátac y Huaraz (3187–3644 m) no tuvieron ninguna hora bajo 0 °C ni bajo 2 °C en el corte lejano. Se muestran los 5 días seguidos con más helada en este píxel. Tabla completa en `logs/curva_sitio.csv`.

![Curva de un sitio](img/curva_sitio.png)

- Las 5 noches tienen helada en WRF (10 de los 40 fotogramas).
- **P(T < 2 °C) pasa de 77 % en cada una de las 5 noches** (máximos de 0.909, 0.897, 0.775, 0.998 y 0.984).
- **P(T < 0 °C) solo pasa el 30 % en 2 noches** (0.648 el 19/06 a las 04:00 y 0.365 el 20/06). La noche del 18/06, WRF marcó entre −0.53 y −0.93 °C y v10b entre 1.40 y 2.39 °C, así que P(T < 0 °C) no pasó de 0.040.
- La fracción de miembros solo se movió en dos horas (0.875 y 0.062). En todas las demás quedó en 0.

### Acción: "si P > 30 %, cubro el cultivo"

Se decide **por noche y por píxel** en la franja de 3500–4500 m del corte lejano: 29 noches × 1105 píxeles = 32 045 píxel-noches, y 1792 de ellas (5.59 %) tuvieron helada en WRF. La probabilidad de la noche es la mayor de sus 5 horas ([`logs/decision_table.md`](logs/decision_table.md)).

| Regla (helada = T < 0 °C) | Noches cubiertas | Heladas atrapadas | Heladas perdidas | Falsas alarmas | % de alarmas falsas | Gasto por 100 noches (C/L = 0.3) |
|---|---|---|---|---|---|---|
| Nunca cubrir | 0 | 0 | 1792 | 0 | — | 5.59 |
| GFS 27 km marca T < 0 | 5029 | 627 (35.0 %) | 1165 | 4402 | 87.5 % | 8.34 |
| v10b marca T < 0 (sí/no) | 1155 | 612 (34.2 %) | 1180 | 543 | 47.0 % | 4.76 |
| 16 U-Nets P > 30 % | 1402 | 697 (38.9 %) | 1095 | 705 | 50.3 % | 4.73 |
| **Gaussiana P > 30 %** | **2073** | **915 (51.1 %)** | **877** | **1158** | **55.9 %** | **4.68** |
| Gaussiana P > 10 % | 4140 | 1336 (74.6 %) | 456 | 2804 | 67.7 % | 5.30 |
| Gaussiana P(T < 2 °C) > 30 % | 11 764 | 1773 (98.9 %) | 19 | 9991 | 84.9 % | 11.07 |
| Cubrir siempre | 32 045 | 1792 | 0 | 30 253 | 94.4 % | 30.00 |

El gasto se mide en unidades de la pérdida L: cada noche cubierta cuesta 0.3 y cada helada sin cubrir cuesta 1.

Cómo leerla:

- **"Cubrir si P > 30 %" atrapa la mitad de las heladas (51 %).** El GFS y el "sí/no" de v10b atrapan un tercio (35 % y 34 %). A cambio, hay más falsas alarmas que con v10b sí/no: 1158 frente a 543.
- Con C/L = 0.3, es la regla más barata de la tabla (4.68 por cada 100 noches, frente a 5.59 si nunca se cubre). La ventaja sobre v10b sí/no es pequeña (4.76).
- "Gaussiana P > 50 %" da exactamente lo mismo que v10b sí/no, porque sin corrección de sesgo P > 50 % equivale a T_v10b < 0 °C. **La probabilidad agrega valor justo cuando el umbral de decisión no es 50 %.**
- Si el error que más duele es perder la cosecha, la regla "P(T < 2 °C) > 30 %" atrapa el 98.9 % de las heladas, pero con 85 % de falsas alarmas.

![Valor económico](img/valor_decision.png)

El valor económico relativo (1 = pronóstico perfecto, 0 = lo mismo que "siempre cubrir" o "nunca cubrir", lo que salga más barato) depende del costo de cada usuario (`logs/valor_relativo.csv`):

| C/L | Gaussiana | 16 U-Nets | v10b sí/no | GFS sí/no |
|---|---|---|---|---|
| 0.1, helada | **0.572** | 0.397 | 0.308 | 0.077 |
| 0.3, helada | **0.234** | 0.220 | 0.212 | −0.703 |
| 0.5, helada | 0.039 | 0.040 | 0.039 | −2.107 |
| 0.1, riesgo (2 °C) | **0.429** | −0.376 | −0.801 | −1.860 |
| 0.3, riesgo (2 °C) | **0.636** | 0.540 | 0.495 | 0.071 |

**Para quien proteger le sale barato frente a la pérdida (C/L bajo), la probabilidad casi duplica el valor del pronóstico sí/no** (0.572 frente a 0.308). Cuando proteger cuesta la mitad de la pérdida, todos los métodos valen casi lo mismo. La curva gris discontinua es el "oráculo" de la sección 4: queda por encima, por las mismas razones.

## 7. Cómo lo sirve la API

La API ya guarda, para cada pronóstico, el mapa de temperatura de 3 km (v10b) por hora. La probabilidad **no requiere correr nada más**: se calcula al momento de la consulta.

> p = Φ((umbral − T) / 0.80), con el umbral y T en °C.

Cuesta una operación por píxel. El umbral es el mismo `frost_c` que ya usan las alertas: 0 °C para helada, 2 °C para riesgo. El valor de σ y su procedencia están en [`frost_sigma.json`](frost_sigma.json), que es lo que lee el agente de la API. Este análisis **no modifica `app_modelo/`**. Si la API devuelve la probabilidad, es porque la integró el agente de la API con este JSON.

Qué conviene decir al presentarla:

1. Es una probabilidad **calibrada en validación**. A 0 °C, en todo el dominio, cuando dice X % hiela cerca de X % de las veces. A 2 °C se queda algo corta.
2. Es mejor que un "sí/no", tanto del GFS como de nuestro propio modelo: el Brier baja un 26 % frente a v10b sí/no y un 77 % frente al GFS sí/no (helada, todo el dominio, noches).
3. Los límites son reales:
   - En la franja de cultivo exagera las probabilidades altas de helada.
   - En noches donde v10b falla por 2 °C o más, la probabilidad de helada sale baja. Ahí la de riesgo (P de T < 2 °C) es la alerta más segura.
   - El σ se midió en junio de 2024, la estación seca. Para días más lejanos del entrenamiento, el corte lejano pedía 1.03 K.
