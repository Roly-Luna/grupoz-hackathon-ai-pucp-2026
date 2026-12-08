# Entrenamiento en Google Colab

Entrena los modelos de *downscaling* GFS (17 x 13, ~27 km) → WRF (70 x 35, ~3 km) de la Cordillera Blanca
(RH %, T K, U y V m/s), los combina en el envío final y genera los artefactos de la API (`bundle/`).
Todo se ejecuta desde tres notebooks en Google Colab y los resultados se guardan en Google Drive.

## Requisitos

- Google Colab con GPU **T4** (Entorno de ejecución > Cambiar tipo de entorno de ejecución > T4 GPU).
- Google Drive con **~15 GB libres** (~6 GB si borra los `resume.pt`, ver "Tiempo y recursos").
- La URL del repositorio en GitHub (se escribe en `REPO_URL`; repositorio publico:
  `https://github.com/Roly-Luna/grupoz-hackathon-ai-pucp-2026.git`).
- Los archivos de datos `train.npz`, `test.npz` y `static.npz` (detalles en [`data/README.md`](data/README.md)).

## Pasos

1. **Datos.** Suba `train.npz`, `test.npz` y `static.npz` a `MyDrive/andes3km/data/` en Google Drive.
2. **Abrir los notebooks.** En Colab: Archivo > Abrir cuaderno > GitHub, y elija `training/notebooks/<notebook>.ipynb`.
   Ponga la URL del repositorio en `REPO_URL` **solo en el primer notebook que ejecute**; queda guardada en
   `MyDrive/andes3km/repo.env` y los demás notebooks la leen de ahí.
3. **`notebooks/eda.ipynb`** (opcional). Análisis exploratorio de los datos. No escribe nada.
4. **`notebooks/processing.ipynb`**. Ejecute todas las celdas en orden. Escribe `MyDrive/andes3km/processed/`;
   el entrenamiento no arranca sin esta carpeta. Basta con hacerlo una vez.
5. **`notebooks/model.ipynb`** (GPU T4). Ejecute las celdas en orden:
   1. secciones 1-7: parámetros, Drive, código, paquetes, GPU, datos y verificación de `processed/`;
   2. secciones 8-9: las 28 U-Nets, una celda por modelo (o la celda opcional que las entrena todas seguidas);
   3. sección 10: los 11 modelos lineales (CPU);
   4. sección 11: estado de todos los modelos;
   5. sección 12: mezcla → `ensemble/submission_v10b.csv`;
   6. sección 13: exportación → `bundle/`.
6. **Instalar el bundle en la API** (desde la raíz del repositorio, con Drive para escritorio o una copia descargada):

   ```bash
   mv app_modelo/artifacts app_modelo/artifacts_backup
   cp -r "<Google Drive>/andes3km/bundle" app_modelo/artifacts
   ```

**Si Colab se desconecta:** vuelva a ejecutar las secciones 1-5 de `model.ipynb` y luego la celda que estaba
corriendo. Cada paso terminado deja un archivo `DONE` y se salta; una U-Net a medias continúa desde la última época
guardada. Para repetir un paso terminado agregue `--force` al comando.

## Notebooks: qué entra y qué sale

| Orden | Notebook | Entra | Sale (en `MyDrive/andes3km/`) |
|---|---|---|---|
| 1 (opcional) | `eda.ipynb` | `data/*.npz` | nada (solo gráficos en el notebook) |
| 2 | `processing.ipynb` | `data/*.npz` | `processed/` |
| 3 | `model.ipynb` | `data/`, `processed/` | `runs/unets/`, `runs/linear/`, `ensemble/submission_v10b.csv`, `bundle/` |

**Código y clonado.** Cada notebook de Colab corre en su propia máquina, así que la primera celda clona el código
en `/content/repo` (solo `training/`, unos segundos). Si ya está clonado en esa sesión, solo trae los commits nuevos.
Ahí solo vive el código: los datos y todos los resultados están en Drive y git nunca los modifica ni los borra.

## Modelos

| Parte | Modelos | Peso |
|---|---|---|
| U-Nets estándar | 16 (`fm30d3`, `fm30d3s7`, ..., `fmo3`) | 0.6 de la media U-Net |
| U-Nets IC (reciben además el GFS de las 00 UTC del día) | 12 (`fic`, ..., `ficw12s7`) | 0.4 de la media U-Net |
| Kernel ridge `r` | `v3pt3h`, `v3pt3q`, `v3pt3e` | 1/3 de la parte lineal |
| MOS locales `m6` | `m3a`, `m4all`, `m4e`, `m3d`, `m4dir`, `m4l5` | 2/3 de `m` |
| MOS de vista diaria `d` | 1 | 1/3 de `m` |
| Mapa de las 00 UTC `mix8` | 1 | todas las horas 00 UTC |

Receta de la mezcla (`configs/ensemble.yaml`):

```
unet = 0.6 * media(16 estándar) + 0.4 * media(12 IC)
m    = 2/3 * m6 + 1/3 * d;     lin = 1/3 * r + 2/3 * m
out  = 0.65 * unet + 0.35 * lin;  RH recortada a [0, 100];  RH < 25 sube la mitad de la distancia a 25
00 UTC: out = mix8 (RH recortada)
```

Las configuraciones están en `configs/members/<nombre>.yaml` (U-Nets) y `configs/linear/*.yaml` (lineales).

## Salidas en Google Drive

Carpeta de trabajo `$ANDES_WORK_DIR`, por defecto `/content/drive/MyDrive/andes3km`:

```
andes3km/
  data/                      train.npz, test.npz, static.npz
  processed/                 manifest.json, standardization.json, splits.json, features.json, time_index.csv, arrays.npz
  runs/unets/<modelo>/       checkpoints/{best.pt, resume.pt}, config.yaml, train_log.csv, metrics.json,
                             plots/*.png, predictions.npz, DONE
  runs/linear/<modelo>/      predictions.npz, bundle.npz (coeficientes), metrics.json, log.txt, DONE
                             (kernel_ridge y mos: una subcarpeta por versión + bundle.npz)
  ensemble/                  submission_v10b.csv, fields.npz, report.json, DONE
  bundle/                    unets/*.pt + members.json, linear/*.npz, manifest.json, static.npz, frost_sigma.json
```

`bundle/` tiene el mismo formato que `app_modelo/artifacts`. `frost_sigma.json` se copia de `configs/frost_sigma.json`.

## Tiempo y recursos

| Paso | Tiempo | Recursos |
|---|---|---|
| `eda.ipynb` | ~15 s (16 vCPU) | CPU, pico de 4.1 GB de RAM |
| `processing.ipynb` | ~20 s (16 vCPU) | CPU, pico de 8.4 GB de RAM |
| 28 U-Nets | 5.7-13.2 min cada una, ~263 min en total (T4) | GPU T4, ~8 GB de RAM |
| 11 modelos lineales | ~14 min en 16 vCPU: kernel ridge 1.1 min, MOS 12.7 min, MOS diario 0.3 min, mix8 0.3 min | CPU, pico de 3.1 GB de RAM (basta el Colab estándar, 12.7 GB) |

Los tiempos de CPU se midieron con 16 vCPU; Colab tiene 2 vCPU, así que esos pasos tardan más.

Espacio en Drive:

| Carpeta | Tamaño |
|---|---|
| `data/` | 0.13 GB |
| `runs/unets/` | ~11 GB con `resume.pt` (~300 MB por U-Net), ~2.4 GB sin ellos |
| `runs/linear/` | ~0.85 GB |
| `bundle/` | 2.9 GB |

Los `resume.pt` solo sirven para reanudar una U-Net a medias; la celda opcional de la sección 11 de `model.ipynb`
los borra en los modelos terminados.

## Comandos

Se ejecutan desde `training/`. Todos aceptan `--work DIR` (por defecto `$ANDES_WORK_DIR`); todos menos `check_data`
aceptan `--force` para repetir un paso terminado.

```
python -m src.check_data    [--data-dir D]                       valida los datos y los copia a <work>/data
python -m src.process                                            construye processed/
python -m src.train_unet    --member NOMBRE                      entrena una U-Net (--list muestra el estado)
python -m src.train_linear  --model {kernel_ridge,mos,day_mos,utc00_mix8} [--version V]
python -m src.blend         [--status]                           mezcla → ensemble/submission_v10b.csv
python -m src.export_bundle                                      genera bundle/
bash scripts/train_all_unets.sh [all|standard|ic]                entrena las U-Nets seguidas
```

`--smoke` (entrenamiento de 1 época con pocos lotes) y `--allow-missing` (mezcla o bundle con los modelos
disponibles) sirven solo para probar la cadena; no producen el envío final.

Pruebas unitarias (datos sintéticos, ~3 min con 16 vCPU): `cd training && python -m pytest tests`.

## Mapa de carpetas

```
training/
  README.md                 esta guía
  requirements.txt          paquetes que Colab no trae
  configs/
    members/<nombre>.yaml   las 28 U-Nets
    linear/*.yaml           kernel ridge, MOS, MOS diario, mapa 00 UTC
    ensemble.yaml           receta de la mezcla
    frost_sigma.json        calibración de helada que se copia al bundle
  data/                     README.md (dónde poner los datos)
  notebooks/                eda.ipynb, processing.ipynb, model.ipynb
  scripts/
    colab_clone.sh          clon parcial (solo training/) o actualización
    train_all_unets.sh      entrena las U-Nets en secuencia, saltando las terminadas
  src/                      paquete Python (python -m src.<módulo>)
    data/, models/, training/, evaluation/   U-Nets: datos, red, entrenamiento, predicción
    linear/                 kernel_ridge.py, mos.py, day_mos.py, utc00_mix8.py
    ensemble/               mezcla y exportación del bundle
    check_data.py, process.py, train_unet.py, train_linear.py, blend.py, export_bundle.py   comandos
  tests/                    pruebas
```
