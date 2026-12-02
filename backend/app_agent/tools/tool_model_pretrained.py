"""Tools that call the downscaling model API (app_modelo)."""

from datetime import UTC, datetime

import httpx

from app_agent.settings import get_settings

PREDICTION_FIELDS = ("id", "RH", "T", "U", "V")


def _model_api(method: str, path: str, **kwargs) -> dict:
    settings = get_settings()
    try:
        response = httpx.request(
            method, f"{settings.model_api_url}{path}", timeout=settings.model_api_timeout_seconds, **kwargs
        )
        response.raise_for_status()
    except httpx.HTTPStatusError as error:
        return {"error": f"Model API rejected the request: {error.response.text}"}
    except httpx.HTTPError as error:
        return {"error": f"Model API is unreachable: {error}"}
    return response.json()


def get_predictions_from_model(submission_id: str) -> dict:
    """
    Predict the WRF surface weather for one grid cell and hour with the pre-trained
    downscaling model (GFS 17x13 -> WRF 70x35, Cordillera Blanca).

    `submission_id` uses the challenge submission format `YYYYMMDDHH_row_col` in UTC,
    e.g. `2024070212_10_20`, with row in [0, 69] and col in [0, 34].
    Returns RH (relative humidity, %), T (2 m temperature, K), U and V (10 m wind, m/s).
    """
    try:
        timestamp, row, col = submission_id.strip().split("_")
        valid_time = datetime.strptime(timestamp, "%Y%m%d%H").replace(tzinfo=UTC)
        cell = {"row": int(row), "col": int(col)}
    except ValueError:
        return {"error": f"Invalid id '{submission_id}'. Expected format YYYYMMDDHH_row_col."}

    body = _model_api("POST", "/v1/predictions", json={"valid_times": [valid_time.isoformat()], "cells": [cell]})
    if "error" in body:
        return body
    prediction = body["predictions"][0]
    return {key: prediction[key] for key in PREDICTION_FIELDS}


def get_model_info() -> dict:
    """
    Describe the downscaling model: name, version, predicted variables and units,
    grid size, and the UTC date range and hours for which predictions are available.
    """
    return _model_api("GET", "/v1/model")

    