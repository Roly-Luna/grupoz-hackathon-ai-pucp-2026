"""Request and response bodies. Predictions follow the Kaggle submission format: id 'YYYYMMDDHH_row_col', RH, T, U, V."""

from datetime import UTC, datetime
from typing import Annotated
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator

GRID_ROWS, GRID_COLS = 70, 35
MAX_TIMES_PER_REQUEST = 24
UNITS = {"RH": "%", "T": "K", "U": "m/s", "V": "m/s"}


class GridCell(BaseModel):
    row: Annotated[int, Field(ge=0, lt=GRID_ROWS, description="WRF row, 0 = south")]
    col: Annotated[int, Field(ge=0, lt=GRID_COLS, description="WRF column, 0 = west")]


class PredictionRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={"examples": [{"valid_times": ["2024-07-02T03:00:00Z"], "cells": [{"row": 10, "col": 5}]}]},
    )

    valid_times: list[datetime] = Field(
        min_length=1, max_length=MAX_TIMES_PER_REQUEST, description="UTC hours to predict (00, 03, ..., 21). Naive values are read as UTC."
    )
    cells: list[GridCell] | None = Field(
        default=None, min_length=1, max_length=GRID_ROWS * GRID_COLS, description="Grid cells to return; default = full 70x35 grid."
    )

    @field_validator("valid_times")
    @classmethod
    def normalize_times(cls, values: list[datetime]) -> list[datetime]:
        utc = [(v if v.tzinfo else v.replace(tzinfo=UTC)).astimezone(UTC) for v in values]
        if any(v.minute or v.second or v.microsecond for v in utc):
            raise ValueError("valid_times must be whole hours")
        return list(dict.fromkeys(utc))  # drop duplicates, keep order


class Prediction(BaseModel):
    id: str = Field(description="Submission id 'YYYYMMDDHH_row_col'", examples=["2024070203_10_05"])
    valid_time: datetime
    row: int
    col: int
    RH: float
    T: float
    U: float
    V: float


class ModelRef(BaseModel):
    name: str
    version: str


class PredictionResponse(BaseModel):
    prediction_id: UUID
    created_at: datetime
    model: ModelRef
    units: dict[str, str] = UNITS
    count: int
    predictions: list[Prediction]


class ModelInfo(BaseModel):
    name: str
    version: str
    description: str
    variables: dict[str, str] = UNITS
    grid: dict[str, int] = {"rows": GRID_ROWS, "cols": GRID_COLS}
    evaluation_hours_utc: list[int]
    available_from: datetime
    available_to: datetime
    max_times_per_request: int = MAX_TIMES_PER_REQUEST


class Health(BaseModel):
    status: str
    database: str
