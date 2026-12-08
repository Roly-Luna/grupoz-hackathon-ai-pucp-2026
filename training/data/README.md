# Datos

Descargue los archivos de la competencia de Kaggle y colóquelos en `MyDrive/andes3km/data/` de Google Drive
(o en esta carpeta, `training/data/`, para una ejecución local).

| Archivo | Obligatorio | Contenido |
|---|---|---|
| `train.npz` | sí | `X` (2935, 17, 13, 4) GFS, `Y` (2935, 70, 35, 4) WRF, `times` (2935,) `YYYYMMDDHH` UTC |
| `test.npz` | sí | `X` (792, 17, 13, 4) GFS, `times` (792,) |
| `static.npz` | sí | `dem` (70, 35), `wrf_lats`, `wrf_lons`, `gfs_lats`, `gfs_lons` |
| `sample_submission.csv` | sí, para el envío | `python -m src.blend` valida con él los ids del envío |

Variables, en este orden: RH (%), T (K), U (m/s), V (m/s).

`python -m src.check_data` (primer paso de los notebooks) encuentra los archivos, valida su formato y su SHA-256 y
los copia a Drive. Si los archivos no son los de la competencia, se detiene (`--allow-other-data` lo permite).
Estos archivos no se suben al repositorio.
