# Qué se está entrenando ahora y para qué

Hay **dos cosas distintas**. No confundirlas:

1. **El CSV para Kaggle ya está listo** (parte A). Es el promedio de dos modelos entrenados con todos los datos.
2. **Lo que corre ahora en Modal es el experimento CorrDiff** (parte B). Sus cuatro modelos `cf1`–`cf4` son auxiliares: no son un ensamble y no van a Kaggle.

## A. El CSV que hay que subir (terminado)

```mermaid
flowchart LR
    D["Todos los datos<br/>18 feb – 30 jun"] --> U["U-Net v3full<br/>(00 UTC con fórmula cerrada)"]
    D --> R["Regresión lineal<br/>por hora"]
    U -->|peso 0.6| P["Promedio"]
    R -->|peso 0.4| P
    P --> C["final_hybrid_0.6v3full_0.4ridgefull.csv"]
```

La receta se validó antes con modelos que **no** vieron el periodo evaluado:

| Corte | Entrena hasta | Evalúa en | U-Net v3 | Promedio 0.6 / 0.4 |
|---|---|---|---:|---:|
| Cercano | 15 jun | 17–30 jun | 0.4762 | 0.4831 |
| Lejano | 14 may | 1–30 jun | 0.4050 | 0.4346 |

## B. Lo que corre ahora: CorrDiff (experimento)

CorrDiff tiene dos pasos: un modelo que predice la media y una difusión que aprende **el error** de ese modelo.

El problema: si medimos el error en las mismas horas con las que el modelo entrenó, el error sale artificialmente pequeño. Por eso se entrenan cuatro copias de la misma U-Net, cada una dejando fuera un bloque de fechas, y se mide el error solo en el bloque que no vio.

```mermaid
flowchart TB
    subgraph P1["Paso 1 · cuatro U-Net auxiliares (misma arquitectura, mismos datos salvo un bloque)"]
        cf1["cf1: deja fuera 18 feb – 17 mar"]
        cf2["cf2: deja fuera 18 mar – 16 abr"]
        cf3["cf3: deja fuera 17 abr – 16 may"]
        cf4["cf4: deja fuera 17 may – 15 jun"]
    end
    P1 --> E["Errores honestos de la U-Net<br/>en todo 18 feb – 15 jun"]
    E --> DF["Paso 2 · difusión<br/>aprende a generar ese error"]
    V["U-Net v2skill<br/>(entrenada hasta 15 jun)"] --> S
    DF --> S["Predicción = U-Net + media de 16 muestras de la difusión"]
    S --> M["Se compara en 17–30 jun<br/>contra 0.4696 (U-Net sola)"]
```

### Cómo leer los números de `cf1`–`cf4`

| Modelo | Bloque evaluado | Skill | Climatología en ese bloque |
|---|---|---:|---:|
| cf1 | 18 feb – 17 mar | 0.4425 | — |
| cf2 | 18 mar – 16 abr | ≈0.50 | 0.3325 |
| cf3 | 17 abr – 16 may | 0.5175 | 0.4206 |
| Validación de junio | 17–30 jun | 0.4696 | 0.1464 |

- **Es el mismo modelo en los cuatro casos.** Lo único que cambia es el bloque de fechas evaluado.
- **Un skill más alto aquí significa un periodo más fácil**, no un modelo mejor: en abril–mayo la climatología sola ya acierta mucho más que en junio.
- **Además, cada bloque tiene datos de entrenamiento antes y después.** El test (julio–agosto) solo tiene datos antes, como la validación de junio.
- **Ninguno de estos cuatro genera un CSV.** Solo sirven para alimentar la difusión.

## Qué decide el experimento

- Si la media del ensamble de CorrDiff supera 0.4696 en 17–30 jun, vale la pena repetirlo con todos los datos.
- Si no la supera, CorrDiff se descarta para esta métrica y el candidato sigue siendo el CSV de la parte A.
