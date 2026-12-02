# JADNet: Cordillera Blanca (GFS → WRF)

Implementación de JADNet (Cui et al., 2026) adaptada a este caso, un *downscaling* de GFS (17×13, ~27 km) a WRF (70×35, ~3 km) de RH, T, U y V. La adaptación conserva estos principios del paper: U-Net residual, GroupNorm + SiLU, self-attention en resoluciones intermedias, FiLM con día del año + hora y aprendizaje del residuo estandarizado `WRF − GFS interpolado`.

## Diagramas

### Preprocesamiento

```mermaid
flowchart LR
    A["train/test.npz<br/>GFS (N,17,13,4)"] --> B["Interpolación bilineal<br/>a la malla WRF (N,4,70,35)<br/>= IGFS"]
    S["static.npz<br/>DEM, lat, lon"] --> C["Canales estáticos<br/>DEM estandarizado + lat/lon en [-1,1]"]
    B --> D["Normalizer.fit (solo train)<br/>μ,σ de IGFS y de WRF−IGFS"]
    Y["WRF (N,70,35,4)"] --> D
    D --> E["IGFS estandarizado"]
    D --> R["Residuo objetivo<br/>(WRF − IGFS − μ_r)/σ_r"]
    E --> X["x = [IGFS(t-k+1..t), estáticos]<br/>k=1 original · k=3 experimental"]
    C --> X
    T["times YYYYMMDDHH"] --> F["[DoY, HoD]"]
```

### Arquitectura

```mermaid
flowchart TB
    x["x (B, 4k+3, 70, 35)"] --> pad["replicate pad → 72×40"]
    t["[DoY, HoD]"] --> emb["sin/cos → MLP → e"]
    pad --> stem["Conv 3×3 → 64"]
    stem --> L0["Nivel 0 · 72×40 · 64ch<br/>2× ResBlock(FiLM)"]
    L0 --> L1["Nivel 1 · 36×20 · 128ch<br/>2× ResBlock(FiLM)"]
    L1 --> L2["Nivel 2 · 18×10 · 128ch<br/>2× ResBlock + Self-Attn"]
    L2 --> L3["Nivel 3 · 9×5 · 256ch<br/>2× ResBlock + Self-Attn"]
    L3 --> mid["Bottleneck<br/>ResBlock+Attn, ResBlock"]
    mid --> D3["Decoder 9×5"] --> D2["Decoder 18×10"] --> D1["Decoder 36×20"] --> D0["Decoder 72×40"]
    L3 -. skip .-> D3
    L2 -. skip .-> D2
    L1 -. skip .-> D1
    L0 -. skip .-> D0
    D0 --> head["GN · SiLU · Conv (init 0)<br/>crop → 70×35"]
    head --> out["R̂ (B,4,70,35)<br/>Ŷ = IGFS + R̂·σ_r + μ_r"]
    emb -. "γ(e), β(e) en cada ResBlock" .-> L0 & L1 & L2 & L3 & mid & D3 & D2 & D1 & D0
```

Bloque residual (Eq. del paper): `h' = Conv2(SiLU(GN(Conv1(SiLU(GN(h)))) ⊙ (1+γ(e)) + β(e))) + skip(h)`.

### Entrenamiento, validación e inferencia

```mermaid
flowchart LR
    cfg["configs/jadnet.yaml<br/>+ --overrides"] --> val["Validación Pydantic<br/>(local, antes de pedir GPU)"]
    val --> modal["Modal T4"]
    modal --> split["Split cronológico<br/>train ≤ 15-jun · embargo 24h · val 17–30 jun"]
    split --> base["Baselines en val:<br/>bilineal y climatología horaria"]
    split --> fit["AdamW + cosine/warmup, AMP,<br/>MSE normalizada multivariable"]
    fit --> ep["Por época: val/loss y skill Kaggle<br/>(horas 00,03,…,21)"]
    ep -->|mejora real| best["best.pt"]
    ep --> last["last.pt (siempre)"]
    ep -->|"sin mejora 8 épocas"| stop["early stopping"]
    best --> sub["Inferencia test → submission.csv<br/>ids/orden == sample_submission"]
    ep --> mlf["MLflow (SQLite)<br/>params, seeds, entorno, métricas, artefactos"]
```

## Decisiones y desviaciones respecto al paper

| Tema | Paper | Aquí | Motivo |
|---|---|---|---|
| Entrada | IERA5 interpolado + estáticos | IGFS bilineal + DEM + lat/lon | No hay máscara tierra/mar; lat/lon permiten sesgos dependientes de la posición |
| Objetivo | residuo estandarizado | igual (`WRF − IGFS`, μ/σ por variable, solo train) | Principio central de JADNet |
| Malla | potencias de 2 | 70×35 → *pad* 72×40 → *crop* | 3 downsamplings exactos |
| Entrenamiento | lr 3e-5, batch 1×16 acum., 2000 épocas | lr 2e-4, batch 16, ≤80 épocas, early stopping | ~2.6k muestras, presupuesto T4 |
| Inicialización | Kaiming uniform | Kaiming + conv final / conv2 / proyección de atención en 0 | El modelo arranca en "IGFS + residuo medio" |
| Métrica de selección | — | skill score oficial en validación | Es la métrica de Kaggle |
| Contexto temporal | no | `context_offsets: [-2, -1, 0, 1, 2]` | GFS es un pronóstico: t+1 y t+2 ya están emitidos en t, así que son entradas operativas válidas. Si falta una hora se usa la más cercana disponible entre t+o y t |
| Dominio GFS | — | encoder del dominio GFS completo 17×13 (`use_coarse_gfs`) → se suma al embedding temporal (FiLM) | La interpolación bilineal solo usa los puntos GFS dentro del recorte WRF; el contexto sinóptico alrededor aporta información (ver abajo) |
| Pesos | — | EMA (decay 0.999) para validar, guardar e inferir | Reduce la varianza entre épocas con pocos datos |
| RH | — | se recorta a [0, 100] | Restricción física |

**Evidencia para v2 (sonda lineal, mismo split train→val, skill oficial).** Ridge por píxel sobre el objetivo centrado:

| Entradas | Skill val |
|---|---|
| GFS bilineal (sin aprender) | −0.136 |
| GFS en t (recorte WRF) | 0.375 |
| GFS t-2..t+2 | 0.386 |
| GFS t + 32 PCs del dominio GFS completo | 0.411 |
| GFS t-2..t+2 + 96 PCs del dominio completo | 0.423 |

El dominio GFS completo es la mayor ganancia y el contexto temporal (incluyendo t+1, t+2) suma algo más. De ahí `use_coarse_gfs` y `context_offsets`.

**Riesgos conocidos**
- **DoY fuera de rango:** test (julio–agosto) cae fuera del rango de DoY visto en train (feb–jun). La validación (17–30 jun) también extrapola DoY respecto a train, así que mide parcialmente ese riesgo. `model.use_doy=false` permite la ablación.
- **Validación corta:** la validación son 14 días (104 horas evaluadas), así que diferencias pequeñas entre runs pueden ser ruido.
- **Bilineal vs. climatología:** en validación el GFS bilineal puntúa por debajo de la climatología (sesgos de GFS en terreno complejo). Por eso el residuo aprendido aporta tanto.
