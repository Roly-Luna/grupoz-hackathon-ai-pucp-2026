"""HTTP routes: model metadata, prediction creation and retrieval."""

from __future__ import annotations

import logging
import time
from datetime import UTC, datetime
from typing import Annotated
from uuid import UUID, uuid4

import numpy as np
import pandas as pd
import psycopg
from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from pydantic import BaseModel

from service.predictor import BlendPredictor
from service.repository import PredictionRepository, PredictionRun
from service.schemas import GRID_COLS, GRID_ROWS, Health, ModelInfo, ModelRef, Prediction, PredictionRequest, PredictionResponse

logger = logging.getLogger(__name__)
router = APIRouter()


def get_predictor(request: Request) -> BlendPredictor:
    return request.app.state.predictor


def get_repository(request: Request) -> PredictionRepository:
    return request.app.state.repository


Predictor = Annotated[BlendPredictor, Depends(get_predictor)]
Repository = Annotated[PredictionRepository, Depends(get_repository)]


def _to_rows(times: list[datetime], values: np.ndarray, cells: list[tuple[int, int]]) -> list[tuple]:
    """Rows (id, valid_time, row, col, RH, T, U, V) in time -> row -> col order, rounded like the submission file."""
    rows_idx, cols_idx = np.array(cells).T
    selected = values[:, :, rows_idx, cols_idx].transpose(0, 2, 1).astype(np.float64).round(4).tolist()  # (T, cells, 4)
    rows = []
    for time_, cell_values in zip(times, selected, strict=True):
        stamp = time_.strftime("%Y%m%d%H")
        for (row, col), (rh, t, u, v) in zip(cells, cell_values, strict=True):
            rows.append((f"{stamp}_{row:02d}_{col:02d}", time_, row, col, rh, t, u, v))
    return rows


def _response(run: PredictionRun, rows: list[tuple]) -> PredictionResponse:
    keys = ("id", "valid_time", "row", "col", "RH", "T", "U", "V")
    return PredictionResponse(
        prediction_id=run.id,
        created_at=run.created_at,
        model=ModelRef(name=run.model_name, version=run.model_version),
        count=len(rows),
        predictions=[Prediction(**dict(zip(keys, row, strict=True))) for row in rows],
    )


@router.get("/health", tags=["system"])
def health(repository: Repository) -> Health:
    return Health(status="ok", database="ok" if repository.ping() else "unavailable")


@router.get("/v1/model", tags=["model"])
def model_info(predictor: Predictor) -> ModelInfo:
    return ModelInfo(
        name=predictor.name,
        version=predictor.version,
        description=predictor.manifest["description"],
        evaluation_hours_utc=list(predictor.evaluation_hours),
        available_from=predictor.available_times[0].tz_localize(UTC),
        available_to=predictor.available_times[-1].tz_localize(UTC),
    )


@router.get("/v1/grid", tags=["model"])
def grid_info(predictor: Predictor) -> dict[str, object]:
    """Expose the actual WRF terrain and coordinate axes already loaded from static.npz."""
    static = predictor.static
    return ResponseGridInfo(
        rows=GRID_ROWS,
        cols=GRID_COLS,
        row_zero="south",
        col_zero="west",
        latitudes=static.wrf_lats.tolist(),
        longitudes=static.wrf_lons.tolist(),
        elevation_m=static.dem.tolist(),
    )


class ResponseGridInfo(BaseModel):
    """The geographic coordinate axes and terrain raster used by this model."""

    rows: int
    cols: int
    row_zero: str
    col_zero: str
    latitudes: list[float]
    longitudes: list[float]
    elevation_m: list[list[float]]

# TO DO: Las predicciones tiene que hacerlo solamento del modelo que se ENTRENo.
# No debe usarse data de test.npz, ni niguna otra data, solamente inferencia del MODELO. Eliminar la carpeta DATA, no debe usarse datos para nada solo hacer inferencia.
# TO DO: Cuando yo actualize los pesos de otros modelos la API debe tomar esos modelos nuevos para empezar con la inferencia.abs
# No debe depender de ningun data set y refactoriza la API de app_model, solo en API deben estar las APIs y en otro archivo de funciones
# extra deben estar en utils.py.
# TO DO: Diseña bien el Json de entrada y de respuesta de esta API con estos nuevos cambios que te he mencionado.
# y ACTUALIZAR el frontend con estos nuevos JSON que te envio.
@router.post("/v1/predictions", status_code=status.HTTP_201_CREATED, tags=["predictions"])
def create_prediction(body: PredictionRequest, response: Response, predictor: Predictor, repository: Repository) -> PredictionResponse:
    """Downscale GFS to the WRF 70x35 grid for the requested UTC hours and store the result."""
    times = [pd.Timestamp(t).tz_localize(None) for t in body.valid_times]
    unavailable = [t.isoformat() for t, ts in zip(body.valid_times, times, strict=True) if not predictor.is_available(ts)]
    if unavailable:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail={
                "message": "No GFS input for these times, or not an evaluated hour (00, 03, ..., 21 UTC)",
                "unavailable": unavailable,
            },
        )
    cells = [(c.row, c.col) for c in body.cells] if body.cells else [(r, c) for r in range(GRID_ROWS) for c in range(GRID_COLS)]
    cells = sorted(set(cells))  # submission order: row -> col

    started = time.perf_counter()
    values = predictor.predict(times)
    rows = _to_rows(body.valid_times, values, cells)
    run = PredictionRun(
        id=uuid4(),
        created_at=datetime.now(UTC),
        model_name=predictor.name,
        model_version=predictor.version,
        valid_times=body.valid_times,
        cell_count=len(cells),
        latency_ms=round((time.perf_counter() - started) * 1000, 1),
    )
    try:
        repository.save(run, rows)
    except psycopg.Error as error:
        logger.exception("Could not store prediction %s", run.id)
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, detail="Prediction could not be stored") from error

    response.headers["Location"] = f"/v1/predictions/{run.id}"
    return _response(run, rows)


@router.get("/v1/predictions/{prediction_id}", tags=["predictions"])
def get_prediction(prediction_id: UUID, repository: Repository) -> PredictionResponse:
    stored = repository.get(prediction_id)
    if stored is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail="Prediction not found")
    run, records = stored
    rows = [
        (r["id"], r["valid_time"], r["grid_row"], r["grid_col"], *(round(r[k], 4) for k in ("rh", "t", "u", "v")))
        for r in records
    ]
    return _response(run, rows)
