"""Fast tests of the HTTP layer: a fake forecaster and an in-memory repository, no weights and no database.

Run from app_modelo/:  python -m pytest tests/test_api.py -q
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from typing import Any
from urllib.parse import urlsplit
from uuid import UUID, uuid4

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from service import handlers
from service.core.blend import V10bForecaster
from service.core.grid import LAT_RANGE, LON_RANGE, LOWEST_PIXEL_M, StaticGrid
from service.core.modes import FAST_UNETS_PER_FAMILY, ForecastMode
from service.core.products import (
    FROST_CALIBRATION_FILE,
    KELVIN,
    FrostCalibration,
    SiteConditions,
    frost_probability,
    nearest_pixel,
)
from service.core.recommendations import ACTIVITIES, Activity, Status, recommend, wind_chill_c
from service.core.timeline import GfsSeries
from service.core.unets import InputRecipe, SeriesInputs, UNetEnsemble
from service.main import create_app
from service.repository import ForecastRecord, StorageUnavailableError
from service.schemas import (
    EXAMPLE_VALID_TIMES,
    FORECAST_REQUEST_EXAMPLES,
    FROST_THRESHOLD_RANGE,
    ILLUSTRATIVE_FORECAST_ID,
    SITES,
    ActivitiesResponse,
    ForecastLinks,
    FrostResponse,
    ModelDescription,
    RecommendationsResponse,
)
from service.settings import APP_ROOT, Settings

ROWS, COLS = np.arange(70)[:, None], np.arange(35)[None, :]
START = "2024-07-09T12:00:00Z"
IMMUTABLE = "public, max-age=31536000, immutable"
STATIC_FILE = APP_ROOT / "artifacts" / "static.npz"
MANIFEST_FILE = APP_ROOT / "artifacts" / "manifest.json"
MEMBERS_FILE = APP_ROOT / "artifacts" / "unets" / "members.json"
FROST_FILE = APP_ROOT / "artifacts" / FROST_CALIBRATION_FILE
FROST_RECORDING = APP_ROOT / "examples" / "responses" / "frost_risk_site.response.json"
# Frost calibration of the fake model: sigma 1 K makes p = Phi(threshold_c - T_c), easy to check by hand.
FAKE_FROST = FrostCalibration(sigma_k=1.0, thresholds_c=(0.0, 2.0), fitted_on="near", checked_on="far", source="test")
# Fake U-Net outputs: standard members predict 10, initial-condition members 20, so the mean shows the family split.
FAMILY_VALUE = {"standard": 10.0, "ic": 20.0}
# Inward rounding of the declared domain bounds and of the lowest pixel (grid.py rounds to 4 and 1 decimals).
BOUND_DECIMALS_TOLERANCE, ELEVATION_TOLERANCE = 1e-4, 0.1
# The 49-frame window gives full context to the 8 targets of 2024-07-10 and to 00 UTC of the next day.
WINDOW_TARGETS = [f"2024-07-10T{hour:02d}:00:00Z" for hour in range(0, 24, 3)] + ["2024-07-11T00:00:00Z"]


def fake_grid() -> StaticGrid:
    """Build a grid with the real coordinates and a simple terrain (100 m to 4230 m).

    Returns:
        The grid.
    """
    return StaticGrid(
        dem=(100.0 + 50.0 * ROWS + 20.0 * COLS).astype(np.float32),
        wrf_lats=np.linspace(-10.2642, -8.4031, 70).astype(np.float32),
        wrf_lons=np.linspace(-78.033, -77.1036, 35).astype(np.float32),
        gfs_lats=(-7.25 - 0.25 * np.arange(17)).astype(np.float32),
        gfs_lons=(-79.0 + 0.25 * np.arange(13)).astype(np.float32),
    )


def fake_fields(grid: StaticGrid, hour: int) -> np.ndarray:
    """Deterministic maps of one hour: RH grows northwards, T falls with height and hour, wind (3, 4) m/s.

    Args:
        grid: The grid (for the terrain).
        hour: UTC hour of the target.

    Returns:
        Maps of shape (4, 70, 35).
    """
    rh = np.broadcast_to(10.0 + ROWS, (70, 35))
    t = 295.0 - 0.0065 * grid.dem - 0.1 * hour
    return np.stack([rh, t, np.full((70, 35), 3.0), np.full((70, 35), 4.0)]).astype(np.float32)


class FakeForecaster:
    """Implements ``handlers.Forecaster`` with the context rules of v10b and deterministic maps."""

    def __init__(self) -> None:
        """Create the fake with its grid and empty call logs."""
        self.grid = fake_grid()
        self.frost = FAKE_FROST
        self.calls: list[tuple[GfsSeries, list[pd.Timestamp]]] = []
        self.modes: list[ForecastMode] = []

    def model_card(self) -> dict[str, Any]:
        """Describe the fake model.

        Returns:
            A card that validates as ``schemas.ModelDescription``.
        """
        member = {"name": "unet", "models": ["a", "b"], "weight": 1.0, "hours_utc": "00-21", "description": "fake"}
        modes = [{"name": "full", "default": True, "description": "fake full", "unet_count": 2,
                  "unets": [{"name": "a", "family": "standard", "weight": 0.6},
                            {"name": "b", "family": "ic", "weight": 0.4}]},
                 {"name": "fast", "default": False, "description": "fake fast", "unet_count": 1,
                  "unets": [{"name": "a", "family": "standard", "weight": 1.0}]}]
        return {
            "name": "jadnet-v10b", "version": "test", "description": "fake model", "kaggle_public_score": 0.52618,
            "recipe": "out = unet", "members": [member], "modes": modes,
            "input_requirements": {"context_hours_before": 12, "context_hours_after": 12, "needs_full_utc_day": True,
                                   "target_hours_utc": list(range(0, 24, 3)),
                                   "context_00_utc": {"context_hours_before": 12, "context_hours_after": 1,
                                                      "needs_full_utc_day": False}},
        }

    def predict(self, series: GfsSeries, targets: list[pd.Timestamp],
                mode: ForecastMode = ForecastMode.FULL) -> np.ndarray:
        """Return the deterministic maps of every target (0.5 K colder in fast mode, to tell the modes apart).

        Args:
            series: The GFS series of the request.
            targets: Target valid times.
            mode: The inference mode.

        Returns:
            Maps of shape (len(targets), 4, 70, 35).
        """
        self.calls.append((series, targets))
        self.modes.append(mode)
        maps = np.stack([fake_fields(self.grid, target.hour) for target in targets])
        if mode is ForecastMode.FAST:
            maps[:, 1] -= 0.5
        return maps


class MemoryRepository:
    """Implements ``repository.ForecastRepository`` in memory; ``available`` simulates a database outage."""

    def __init__(self) -> None:
        """Create an empty store."""
        self.records: dict[UUID, ForecastRecord] = {}
        self.available = True

    def ping(self) -> bool:
        """Report availability.

        Returns:
            The ``available`` flag.
        """
        return self.available

    def save(self, record: ForecastRecord) -> None:
        """Store a forecast.

        Args:
            record: The forecast.

        Raises:
            StorageUnavailableError: When unavailable.
        """
        if not self.available:
            raise StorageUnavailableError("down")
        self.records[record.id] = record

    def get(self, forecast_id: UUID) -> ForecastRecord | None:
        """Load a forecast.

        Args:
            forecast_id: Its identifier.

        Returns:
            The forecast or None.

        Raises:
            StorageUnavailableError: When unavailable.
        """
        if not self.available:
            raise StorageUnavailableError("down")
        return self.records.get(forecast_id)

    def delete(self, forecast_id: UUID) -> bool:
        """Remove a forecast.

        Args:
            forecast_id: Its identifier.

        Returns:
            True when it existed.

        Raises:
            StorageUnavailableError: When unavailable.
        """
        if not self.available:
            raise StorageUnavailableError("down")
        return self.records.pop(forecast_id, None) is not None


def frame(rh: float = 60.0, t: float = 285.0, u: float = 1.0, v: float = -1.0) -> dict[str, list[list[float]]]:
    """Build a constant GFS frame.

    Args:
        rh: Relative humidity (%).
        t: Temperature (K).
        u: Zonal wind (m/s).
        v: Meridional wind (m/s).

    Returns:
        The frame as sent in a request.
    """
    return {name: [[value] * 13 for _ in range(17)] for name, value in {"rh": rh, "t": t, "u": u, "v": v}.items()}


def body(start: str = START, hours: int = 49, **extra: Any) -> dict[str, Any]:
    """Build a request body with constant frames.

    Args:
        start: Valid time of the first frame.
        hours: Number of frames.
        **extra: Other top-level fields (target_times, cells, client_reference).

    Returns:
        The request body.
    """
    return {"gfs": {"start_time": start, "frames": [frame() for _ in range(hours)]}, **extra}


@pytest.fixture
def forecaster() -> FakeForecaster:
    """Provide a fresh fake model.

    Returns:
        The fake forecaster.
    """
    return FakeForecaster()


@pytest.fixture
def repository() -> MemoryRepository:
    """Provide an empty in-memory repository.

    Returns:
        The repository.
    """
    return MemoryRepository()


@pytest.fixture
def client(forecaster: FakeForecaster, repository: MemoryRepository) -> Iterator[TestClient]:
    """Provide a test client of an app wired to the fakes.

    Args:
        forecaster: The fake model.
        repository: The in-memory repository.

    Yields:
        The client.
    """
    with TestClient(create_app(forecaster, repository)) as test_client:
        yield test_client


def lat_lon(forecaster: FakeForecaster, row: int, col: int) -> dict[str, float]:
    """Coordinates of a WRF pixel of the fake grid.

    Args:
        forecaster: The fake model.
        row: WRF row.
        col: WRF column.

    Returns:
        The ``lat`` and ``lon`` query parameters.
    """
    return {"lat": float(forecaster.grid.wrf_lats[row]), "lon": float(forecaster.grid.wrf_lons[col])}


def site(t_c: float, rh: float = 60.0, wind_ms: float = 2.0) -> SiteConditions:
    """Build site weather for the core tests.

    Args:
        t_c: Temperature (°C).
        rh: Relative humidity (%).
        wind_ms: Wind speed (m/s).

    Returns:
        The site conditions (wind blowing from the south).
    """
    return SiteConditions(t_k=t_c + 273.15, t_c=t_c, rh=rh, dew_point_c=t_c - 5.0, wind_speed_ms=wind_ms,
                          wind_direction_deg=180.0, u=0.0, v=wind_ms)


def no_render(*args: Any) -> bytes:
    """Stand-in for ``render_map`` that fails, to prove a 304 does not draw the map.

    Args:
        *args: The render arguments.

    Raises:
        AssertionError: Always.
    """
    raise AssertionError("render_map must not run for a 304")


@pytest.fixture
def forecast_id(client: TestClient) -> str:
    """Create a full-grid forecast for 2024-07-10 and return its id.

    Args:
        client: The test client.

    Returns:
        The forecast id.
    """
    response = client.post("/v1/forecasts", json=body())
    assert response.status_code == 201
    return response.json()["forecast_id"]


def test_health_reports_model_and_database(client: TestClient, repository: MemoryRepository) -> None:
    """Health is ok with both parts and degraded when the database is down.

    Args:
        client: The test client.
        repository: The in-memory repository.
    """
    assert client.get("/health").json() == {"status": "ok", "model_loaded": True, "database": "ok"}
    repository.available = False
    assert client.get("/health").json() == {"status": "degraded", "model_loaded": True, "database": "unavailable"}


def test_model_card_describes_input_and_output(client: TestClient) -> None:
    """The model card exposes the score, members and both grids.

    Args:
        client: The test client.
    """
    card = client.get("/v1/model").json()
    assert card["name"] == "jadnet-v10b" and card["kaggle_public_score"] == 0.52618
    assert len(card["input"]["grid"]["lats"]) == 17 and len(card["input"]["grid"]["lons"]) == 13
    assert [v["name"] for v in card["input"]["variables"]] == ["rh", "t", "u", "v"]
    assert card["input"]["context_hours_before"] == 12 and card["input"]["needs_full_utc_day"] is True
    assert card["input"]["context_00_utc"] == {"context_hours_before": 12, "context_hours_after": 1,
                                               "needs_full_utc_day": False}
    assert card["output"]["grid"]["row_order"] == "south_to_north" and len(card["output"]["grid"]["lats"]) == 70
    assert card["output"]["elevation_range_m"] == [100.0, 4230.0]


def test_create_forecast_full_grid(client: TestClient, forecaster: FakeForecaster) -> None:
    """The recommended window yields the 9 targets with full context, the full maps and a Location header.

    Args:
        client: The test client.
        forecaster: The fake model.
    """
    response = client.post("/v1/forecasts", json=body(client_reference="site-1"))
    assert response.status_code == 201
    payload = response.json()
    assert response.headers["location"] == f"/v1/forecasts/{payload['forecast_id']}"
    assert [f["valid_time"].replace("+00:00", "Z") for f in payload["forecasts"]] == WINDOW_TARGETS
    assert payload["warnings"] == [] and payload["client_reference"] == "site-1"
    assert payload["input"] == {"start_time": "2024-07-09T12:00:00Z", "end_time": "2024-07-11T12:00:00Z", "hours": 49}
    first = payload["forecasts"][0]
    assert np.array(first["grid"]["rh"]).shape == (70, 35) and "cells" not in first
    assert first["grid"]["t"][0][0] == pytest.approx(295.0 - 0.0065 * 100.0, abs=1e-3)
    assert first["summary"]["rh"] == {"min": 10.0, "mean": 44.5, "max": 79.0}
    series, targets = forecaster.calls[0]
    assert series.cube.shape == (49, 17, 13, 4) and series.times[0] == pd.Timestamp("2024-07-09 12:00")
    assert float(series.cube[0, 0, 0, 1]) == 285.0 and len(targets) == len(WINDOW_TARGETS)


def test_create_forecast_selected_cells(client: TestClient) -> None:
    """Requested cells are deduplicated, sorted and returned without the grid.

    Args:
        client: The test client.
    """
    cells = [{"row": 35, "col": 17}, {"row": 0, "col": 0}, {"row": 35, "col": 17}]
    payload = client.post("/v1/forecasts", json=body(cells=cells)).json()
    assert "grid" not in payload
    picked = payload["forecasts"][0]["cells"]
    assert [(c["row"], c["col"]) for c in picked] == [(0, 0), (35, 17)]
    assert picked[1]["elevation_m"] == 100.0 + 50 * 35 + 20 * 17
    assert (picked[1]["rh"], picked[1]["u"], picked[1]["v"]) == (45.0, 3.0, 4.0)


def test_explicit_target_with_short_context_warns(client: TestClient) -> None:
    """An explicit target is accepted with a warning when part of its context is missing.

    Args:
        client: The test client.
    """
    response = client.post("/v1/forecasts", json=body("2024-07-10T00:00:00Z", 24, target_times=["2024-07-10T03:00Z"]))
    assert response.status_code == 201
    warnings = response.json()["warnings"]
    assert len(warnings) == 1 and "9 context hour(s)" in warnings[0]


def test_utc00_target_needs_only_its_own_context(client: TestClient) -> None:
    """A 00 UTC target needs 12 h before and 1 h after it, not its whole day nor 12 h after.

    Args:
        client: The test client.
    """
    response = client.post("/v1/forecasts", json=body("2024-07-09T12:00:00Z", 14))
    assert response.status_code == 201
    payload = response.json()
    assert [f["valid_time"].replace("+00:00", "Z") for f in payload["forecasts"]] == ["2024-07-10T00:00:00Z"]
    assert payload["warnings"] == []


def test_default_targets_need_full_context(client: TestClient) -> None:
    """Without target_times, a window too short for any target is rejected with guidance.

    Args:
        client: The test client.
    """
    response = client.post("/v1/forecasts", json=body("2024-07-10T00:00:00Z", 24))
    assert response.status_code == 422
    assert "full context" in response.json()["detail"]["message"]


@pytest.mark.parametrize(("target", "fragment"), [("2024-07-10T04:00:00Z", "is not predicted"),
                                                  ("2024-07-12T00:00:00Z", "outside the GFS window")])
def test_invalid_target_times(client: TestClient, target: str, fragment: str) -> None:
    """Targets must be model hours inside the window.

    Args:
        client: The test client.
        target: Requested target time.
        fragment: Text expected in the first error line.
    """
    response = client.post("/v1/forecasts", json=body(target_times=[target]))
    assert response.status_code == 422
    assert fragment in response.json()["detail"]["errors"][0]


def test_frame_shape_error_names_the_frame(client: TestClient) -> None:
    """A field with a wrong shape is reported with its frame index and field name.

    Args:
        client: The test client.
    """
    request = body()
    request["gfs"]["frames"][3]["rh"] = request["gfs"]["frames"][3]["rh"][:16]
    response = client.post("/v1/forecasts", json=request)
    assert response.status_code == 422
    detail = response.json()["detail"]
    assert detail["message"] == "Invalid request" and detail["errors"][0].startswith("body.gfs.frames.3.rh: ")


def test_rejects_implausible_values_and_windows(client: TestClient) -> None:
    """Temperature in °C, too many frames and fractional start hours are rejected.

    Args:
        client: The test client.
    """
    request = body(hours=2)
    request["gfs"]["frames"][1] = frame(t=15.0)
    assert client.post("/v1/forecasts", json=request).status_code == 422
    assert client.post("/v1/forecasts", json=body(hours=97)).status_code == 422
    assert client.post("/v1/forecasts", json=body("2024-07-09T12:30:00Z")).status_code == 422


def test_database_outage_returns_503(client: TestClient, repository: MemoryRepository) -> None:
    """A forecast that cannot be stored answers 503.

    Args:
        client: The test client.
        repository: The in-memory repository.
    """
    repository.available = False
    response = client.post("/v1/forecasts", json=body())
    assert response.status_code == 503 and "could not be stored" in response.json()["detail"]["message"]


def test_read_forecast(client: TestClient) -> None:
    """A stored forecast reads back identical, can be filtered by cells and unknown ids give 404.

    Args:
        client: The test client.
    """
    created = client.post("/v1/forecasts", json=body()).json()
    assert client.get(f"/v1/forecasts/{created['forecast_id']}").json() == created
    picked = client.get(f"/v1/forecasts/{created['forecast_id']}", params={"cells": "35:17,0:0"}).json()
    assert [(c["row"], c["col"]) for c in picked["forecasts"][0]["cells"]] == [(0, 0), (35, 17)]
    bad = client.get(f"/v1/forecasts/{created['forecast_id']}", params={"cells": "35-17,99:0"})
    assert bad.status_code == 422 and len(bad.json()["detail"]["errors"]) == 2
    assert client.get(f"/v1/forecasts/{uuid4()}").status_code == 404


@pytest.mark.parametrize("variable", ["rh", "t", "wind"])
def test_map_png(client: TestClient, forecast_id: str, variable: str) -> None:
    """Every map variable renders a PNG.

    Args:
        client: The test client.
        forecast_id: Id of a stored full-grid forecast for 2024-07-10.
        variable: Map variable to draw.
    """
    response = client.get(f"/v1/forecasts/{forecast_id}/maps/{variable}.png",
                          params={"valid_time": "2024-07-10T06:00:00Z"})
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/png" and response.content.startswith(b"\x89PNG")


def test_map_errors(client: TestClient, forecast_id: str) -> None:
    """Unknown hours and variables are rejected.

    Args:
        client: The test client.
        forecast_id: Id of a stored full-grid forecast for 2024-07-10.
    """
    missing = client.get(f"/v1/forecasts/{forecast_id}/maps/rh.png", params={"valid_time": "2024-07-10T01:00:00Z"})
    assert missing.status_code == 422
    assert client.get(f"/v1/forecasts/{forecast_id}/maps/pressure.png").status_code == 422


def test_point_series(client: TestClient, forecast_id: str, forecaster: FakeForecaster) -> None:
    """The point endpoint picks the nearest pixel and derives site variables.

    Args:
        client: The test client.
        forecast_id: Id of a stored full-grid forecast for 2024-07-10.
        forecaster: The fake model.
    """
    lat, lon = float(forecaster.grid.wrf_lats[35]), float(forecaster.grid.wrf_lons[17])
    payload = client.get(f"/v1/forecasts/{forecast_id}/point", params={"lat": lat + 0.005, "lon": lon}).json()
    assert (payload["location"]["row"], payload["location"]["col"]) == (35, 17)
    assert payload["location"]["distance_km"] == pytest.approx(0.55, abs=0.01)
    first = payload["series"][0]
    assert len(payload["series"]) == len(WINDOW_TARGETS)
    assert first["wind_speed_ms"] == 5.0 and first["wind_direction_deg"] == pytest.approx(216.9, abs=0.05)
    assert first["t_c"] == pytest.approx(first["t_k"] - 273.15, abs=0.01) and first["dew_point_c"] < first["t_c"]
    outside = client.get(f"/v1/forecasts/{forecast_id}/point", params={"lat": -12.0, "lon": -77.5})
    assert outside.status_code == 422
    assert outside.json()["detail"]["errors"] == [f"query.lat: Input should be greater than or equal to "
                                                  f"{LAT_RANGE[0]}"]


def test_alerts(client: TestClient, forecast_id: str, forecaster: FakeForecaster) -> None:
    """Hazard counts, worst pixels, levels and the elevation filter follow the documented rules.

    Args:
        client: The test client.
        forecast_id: Id of a stored full-grid forecast for 2024-07-10.
        forecaster: The fake model.
    """
    dem = forecaster.grid.dem.astype(np.float64)
    payload = client.get(f"/v1/forecasts/{forecast_id}/alerts").json()
    first = payload["times"][0]
    frost_pixels = int((295.0 - 0.0065 * dem - 273.15 < 0.0).sum())
    assert first["frost"]["pixels"] == frost_pixels and first["frost"]["worst"]["elevation_m"] == 4230.0
    assert first["dry_air"]["pixels"] == 350 and first["dry_air"]["area_pct"] == 14.29
    assert first["dry_air"]["worst"]["value"] == 10.0
    assert first["strong_wind"] == {"pixels": 0, "area_pct": 0.0, "worst": None}
    assert first["level"] == "moderate" and payload["overall_level"] == "moderate"
    windy = client.get(f"/v1/forecasts/{forecast_id}/alerts", params={"wind_ms": 4, "max_elevation_m": 1000}).json()
    assert windy["pixels_considered"] == int((dem <= 1000).sum())
    assert windy["times"][0]["strong_wind"]["area_pct"] == 100.0 and windy["overall_level"] == "high"
    assert client.get(f"/v1/forecasts/{forecast_id}/alerts", params={"max_elevation_m": 50}).status_code == 422
    lowest = client.get(f"/v1/forecasts/{forecast_id}/alerts", params={"max_elevation_m": LOWEST_PIXEL_M}).json()
    assert lowest["pixels_considered"] == int((dem <= LOWEST_PIXEL_M).sum())


def test_openapi_documents_one_error_body(client: TestClient) -> None:
    """Every documented 422 response uses the same ``ErrorResponse`` schema as the business-rule errors.

    Args:
        client: The test client.
    """
    paths = client.get("/openapi.json").json()["paths"]
    invalid = [op["responses"]["422"] for item in paths.values() for op in item.values() if "422" in op["responses"]]
    assert invalid and all(response["content"]["application/json"]["schema"] == {"$ref": "#/components/schemas/"
                                                                                         "ErrorResponse"}
                           for response in invalid)


def test_forecast_links_are_absolute_and_work(client: TestClient, forecaster: FakeForecaster) -> None:
    """POST and GET return absolute links whose maps, point, alerts and recommendations answer.

    Args:
        client: The test client.
        forecaster: The fake model.
    """
    created = client.post("/v1/forecasts", json=body(cells=[{"row": 35, "col": 17}])).json()
    links = created["links"]
    forecast_id = created["forecast_id"]
    assert links["self"] == f"http://testserver/v1/forecasts/{forecast_id}"
    assert links["activities"] == "http://testserver/v1/activities"
    assert [m["valid_time"].replace("+00:00", "Z") for m in links["maps"]] == WINDOW_TARGETS
    image = client.get(links["maps"][2]["t"])
    assert links["maps"][2]["t"].startswith("http://testserver/") and image.content.startswith(b"\x89PNG")
    assert urlsplit(links["maps"][2]["wind"]).query == "valid_time=2024-07-10T06%3A00%3A00Z"
    assert client.get(links["point"].format(**lat_lon(forecaster, 35, 17))).status_code == 200
    assert client.get(links["alerts"]).status_code == 200
    planned = client.get(links["recommendations"].format(activity="spraying", **lat_lon(forecaster, 35, 17)))
    assert planned.status_code == 200 and planned.json()["activity"]["id"] == "spraying"
    read = client.get(links["self"], params={"cells": "1:1"}).json()
    assert read["links"] == links


def test_cache_headers_and_conditional_requests(client: TestClient, forecast_id: str, forecaster: FakeForecaster,
                                                monkeypatch: pytest.MonkeyPatch) -> None:
    """Stored-forecast GETs are immutable with an ETag, honour If-None-Match with 304 and skip the rendering.

    Args:
        client: The test client.
        forecast_id: Id of a stored full-grid forecast for 2024-07-10.
        forecaster: The fake model.
        monkeypatch: Pytest monkeypatch fixture.
    """
    site_query = lat_lon(forecaster, 35, 17)
    urls = [
        (f"/v1/forecasts/{forecast_id}", {}),
        (f"/v1/forecasts/{forecast_id}/maps/t.png", {"valid_time": "2024-07-10T06:00:00Z"}),
        (f"/v1/forecasts/{forecast_id}/point", site_query),
        (f"/v1/forecasts/{forecast_id}/alerts", {}),
        (f"/v1/forecasts/{forecast_id}/recommendations", {"activity": "drone_flight", **site_query}),
        (f"/v1/forecasts/{forecast_id}/frost", {"threshold_c": 2, "cells": "35:17", **site_query}),
        (f"/v1/forecasts/{forecast_id}/frost.png", {"valid_time": "2024-07-10T06:00:00Z"}),
    ]
    tags = set()
    for url, params in urls:
        first = client.get(url, params=params)
        etag = first.headers["etag"]
        assert first.status_code == 200 and first.headers["cache-control"] == IMMUTABLE and etag.startswith('"')
        again = client.get(url, params=params, headers={"If-None-Match": f'"other", W/{etag}'})
        assert again.status_code == 304 and again.content == b""
        assert again.headers["etag"] == etag and again.headers["cache-control"] == IMMUTABLE
        assert client.get(url, params=params, headers={"If-None-Match": '"stale"'}).status_code == 200
        tags.add(etag)
    assert len(tags) == len(urls)
    other_hour = client.get(f"/v1/forecasts/{forecast_id}/maps/t.png", params={"valid_time": "2024-07-10T09:00:00Z"})
    assert other_hour.headers["etag"] not in tags
    monkeypatch.setattr(handlers, "render_map", no_render)
    star = client.get(urls[1][0], params=urls[1][1], headers={"If-None-Match": "*"})
    assert star.status_code == 304


def test_post_is_not_cached_and_errors_carry_no_cache_headers(client: TestClient) -> None:
    """POST responses are no-store; a 404 is not marked immutable.

    Args:
        client: The test client.
    """
    created = client.post("/v1/forecasts", json=body())
    assert created.headers["cache-control"] == "no-store" and "etag" not in created.headers
    missing = client.get(f"/v1/forecasts/{uuid4()}")
    assert missing.status_code == 404 and "cache-control" not in missing.headers


def test_delete_forecast(client: TestClient, forecast_id: str, repository: MemoryRepository) -> None:
    """DELETE answers 204, the forecast and its products are then 404, and storage failures give 503.

    Args:
        client: The test client.
        forecast_id: Id of a stored full-grid forecast for 2024-07-10.
        repository: The in-memory repository.
    """
    deleted = client.delete(f"/v1/forecasts/{forecast_id}")
    assert deleted.status_code == 204 and deleted.content == b""
    assert client.get(f"/v1/forecasts/{forecast_id}").status_code == 404
    assert client.get(f"/v1/forecasts/{forecast_id}/alerts").status_code == 404
    again = client.delete(f"/v1/forecasts/{forecast_id}")
    assert again.status_code == 404 and "not found" in again.json()["detail"]["message"]
    assert client.delete("/v1/forecasts/not-a-uuid").status_code == 422
    repository.available = False
    assert client.delete(f"/v1/forecasts/{uuid4()}").status_code == 503


@pytest.mark.parametrize(("origins", "allowed"), [("http://localhost:5173, https://app.example.org",
                                                   "http://localhost:5173"),
                                                  ("*", "*")])
def test_cors_enabled(forecaster: FakeForecaster, repository: MemoryRepository, origins: str, allowed: str) -> None:
    """With CORS_ORIGINS set, preflights allow DELETE and responses expose Location and ETag.

    Args:
        forecaster: The fake model.
        repository: The in-memory repository.
        origins: Value of the CORS_ORIGINS setting.
        allowed: Expected Access-Control-Allow-Origin.
    """
    with TestClient(create_app(forecaster, repository, Settings(cors_origins=origins))) as cors_client:
        origin = "http://localhost:5173"
        preflight = cors_client.options("/v1/forecasts/x", headers={"Origin": origin,
                                                                    "Access-Control-Request-Method": "DELETE"})
        assert preflight.status_code == 200 and preflight.headers["access-control-allow-origin"] == allowed
        assert "DELETE" in preflight.headers["access-control-allow-methods"]
        created = cors_client.post("/v1/forecasts", json=body(hours=14), headers={"Origin": origin})
        exposed = {h.strip().lower() for h in created.headers["access-control-expose-headers"].split(",")}
        assert created.headers["access-control-allow-origin"] == allowed and {"location", "etag"} <= exposed
        foreign = cors_client.get("/health", headers={"Origin": "http://evil.example"})
        assert ("access-control-allow-origin" in foreign.headers) == (allowed == "*")


def test_cors_disabled_by_default(client: TestClient) -> None:
    """Without CORS_ORIGINS no CORS header is sent.

    Args:
        client: The test client.
    """
    response = client.get("/health", headers={"Origin": "http://localhost:5173"})
    assert "access-control-allow-origin" not in response.headers


def test_activities_catalogue(client: TestClient) -> None:
    """The catalogue lists the six activities with their rules and matches its OpenAPI example.

    Args:
        client: The test client.
    """
    payload = client.get("/v1/activities").json()
    assert [a["id"] for a in payload["activities"]] == [a.value for a in Activity]
    assert "not a trained model" in payload["method"]
    spraying = payload["activities"][0]
    assert spraying["rules"][0] == {"variable": "wind_speed_ms", "unit": "m/s", "label": "viento", "ideal_min": 1.0,
                                    "ideal_max": 4.0, "tolerated_min": 1.0, "tolerated_max": 5.0}
    example = ActivitiesResponse.model_config["json_schema_extra"]["examples"][0]
    assert example == {"method": payload["method"], "activities": [spraying]}


def test_recommendations_frost_protection(client: TestClient, forecast_id: str, forecaster: FakeForecaster) -> None:
    """At 3200 m the fake forecast crosses 2 °C and 0 °C: risk first, frost from 12 UTC, act_before set.

    The fake temperature there is 1.05 °C - 0.1 °C per UTC hour of the target.

    Args:
        client: The test client.
        forecast_id: Id of a stored full-grid forecast for 2024-07-10.
        forecaster: The fake model.
    """
    params = {"activity": "frost_protection", **lat_lon(forecaster, 60, 5)}
    payload = client.get(f"/v1/forecasts/{forecast_id}/recommendations", params=params).json()
    assert payload["location"]["elevation_m"] == 3200.0
    assert [t["status"] for t in payload["times"]] == ["fair"] * 4 + ["poor"] * 4 + ["fair"]
    assert payload["act_before"].replace("+00:00", "Z") == "2024-07-10T12:00:00Z"
    assert payload["act_before_local"] == "2024-07-10T07:00:00-05:00"
    assert [a["valid_time"].replace("+00:00", "Z") for a in payload["avoid"]] == WINDOW_TARGETS[4:8]
    assert payload["avoid"][0]["reasons"] == ["helada -0.1 °C ✗"]
    assert payload["times"][0]["reasons"] == ["riesgo de helada 1.1 °C ~"]
    windows = payload["best_windows"]
    assert [(w["slots"], w["quality"]) for w in windows] == [(4, "fair"), (1, "fair")]
    assert windows[0]["start_local"] == "2024-07-09T19:00:00-05:00" and windows[0]["end_local"] == \
        "2024-07-10T04:00:00-05:00"
    assert payload["summary"].startswith("Helada prevista desde el 10/07 a las 07:00 hora de Lima")
    assert "con riesgo desde el 09/07 a las 19:00" in payload["summary"]


def test_recommendations_good_and_poor_hours(client: TestClient, forecast_id: str,
                                             forecaster: FakeForecaster) -> None:
    """At 2190 m with 5 m/s wind: every hour suits mountaineering, none suits spraying (too cold).

    Args:
        client: The test client.
        forecast_id: Id of a stored full-grid forecast for 2024-07-10.
        forecaster: The fake model.
    """
    url = f"/v1/forecasts/{forecast_id}/recommendations"
    climb = client.get(url, params={"activity": "mountaineering", **lat_lon(forecaster, 35, 17)}).json()
    assert [w["slots"] for w in climb["best_windows"]] == [9] and climb["avoid"] == []
    assert all(t["score"] == 1.0 and t["status"] == "good" for t in climb["times"])
    first = climb["times"][0]
    assert first["conditions"]["wind_speed_ms"] == 5.0 and first["reasons"][0] == "viento 5.0 m/s ✓"
    assert first["conditions"]["wind_chill_c"] < first["conditions"]["t_c"]
    assert climb["summary"].startswith("Mejor ventana para ascender o hacer trekking: del 09/07 19:00 al 10/07 19:00")
    spray = client.get(url, params={"activity": "spraying", **lat_lon(forecaster, 35, 17)}).json()
    assert spray["best_windows"] == [] and len(spray["avoid"]) == 9 and spray["act_before"] is None
    assert all(t["score"] == 0.0 for t in spray["times"])
    assert spray["times"][0]["reasons"][0] == "viento 5.0 m/s ~"
    assert spray["avoid"][0]["reasons"] == ["temperatura 7.6 °C ✗"]
    assert spray["summary"].endswith("el factor limitante más frecuente es: temperatura.")
    RecommendationsResponse.model_validate(spray)


def test_recommendations_errors(client: TestClient, forecast_id: str, forecaster: FakeForecaster) -> None:
    """Unknown activities, sites outside the domain and unknown forecasts are rejected.

    Args:
        client: The test client.
        forecast_id: Id of a stored full-grid forecast for 2024-07-10.
        forecaster: The fake model.
    """
    url = f"/v1/forecasts/{forecast_id}/recommendations"
    unknown = client.get(url, params={"activity": "surfing", **lat_lon(forecaster, 35, 17)})
    assert unknown.status_code == 422 and unknown.json()["detail"]["errors"][0].startswith("query.activity: ")
    outside = client.get(url, params={"activity": "spraying", "lat": -9.5, "lon": -76.0})
    assert outside.status_code == 422
    assert outside.json()["detail"]["errors"] == [f"query.lon: Input should be less than or equal to {LON_RANGE[1]}"]
    missing = client.get(f"/v1/forecasts/{uuid4()}/recommendations",
                         params={"activity": "spraying", **lat_lon(forecaster, 35, 17)})
    assert missing.status_code == 404


def test_wind_chill_formula() -> None:
    """Wind chill follows the Environment Canada / NWS formula and equals T outside its domain."""
    assert wind_chill_c(-10.0, 20.0 / 3.6) == pytest.approx(-17.86, abs=0.01)
    assert wind_chill_c(12.0, 10.0) == 12.0
    assert wind_chill_c(-5.0, 1.0) == -5.0


def test_windows_split_on_gaps_and_rank() -> None:
    """Good hours more than 3 h apart form separate windows, ranked by length; fair hours count only without good."""
    start = datetime(2024, 7, 10, tzinfo=UTC)
    times = [start + timedelta(hours=h) for h in (0, 3, 6, 12, 15, 18, 21)]
    sites = [site(15.0), site(15.0), site(30.0), site(15.0), site(15.0), site(15.0), site(15.0, wind_ms=4.5)]
    result = recommend(Activity.SPRAYING, times, sites)
    assert [s.status for s in result.slots] == [Status.GOOD] * 2 + [Status.POOR] + [Status.GOOD] * 3 + [Status.FAIR]
    assert [len(w.slots) for w in result.windows] == [3, 2]
    assert result.windows[0].slots[0].valid_time == times[3]
    assert result.slots[-1].score == pytest.approx(0.875)
    gap = recommend(Activity.SPRAYING, [start, start + timedelta(hours=6)], [site(15.0), site(15.0)])
    assert [len(w.slots) for w in gap.windows] == [1, 1]
    fair_only = recommend(Activity.SPRAYING, times[:2], [site(15.0, wind_ms=4.5)] * 2)
    assert [(len(w.slots), w.quality) for w in fair_only.windows] == [(2, Status.FAIR)]
    assert fair_only.summary.startswith("Ningún horario pronosticado es ideal para fumigar")
    assert set(ACTIVITIES) == set(Activity)


def test_openapi_documents_new_endpoints(client: TestClient) -> None:
    """New endpoints, the 304 and 204 responses, the cache headers and the examples are in the OpenAPI document.

    Args:
        client: The test client.
    """
    paths = client.get("/openapi.json").json()["paths"]
    for path in ("/v1/forecasts/{forecast_id}", "/v1/forecasts/{forecast_id}/maps/{variable}.png",
                 "/v1/forecasts/{forecast_id}/point", "/v1/forecasts/{forecast_id}/alerts",
                 "/v1/forecasts/{forecast_id}/recommendations", "/v1/forecasts/{forecast_id}/frost",
                 "/v1/forecasts/{forecast_id}/frost.png"):
        responses = paths[path]["get"]["responses"]
        assert "304" in responses and set(responses["200"]["headers"]) == {"Cache-Control", "ETag"}
    assert set(paths["/v1/forecasts/{forecast_id}"]["delete"]["responses"]) == {"204", "404", "422", "503"}
    assert "Location" in paths["/v1/forecasts"]["post"]["responses"]["201"]["headers"]
    assert "not a trained model" in paths["/v1/forecasts/{forecast_id}/recommendations"]["get"]["description"]
    assert "/v1/activities" in paths
    for model in (ForecastLinks, RecommendationsResponse, ActivitiesResponse, FrostResponse):
        model.model_validate(model.model_config["json_schema_extra"]["examples"][0])


@pytest.mark.skipif(not STATIC_FILE.exists(), reason="artifacts/static.npz is not in the repository")
def test_domain_constants_match_static_grid() -> None:
    """The declared coordinate and elevation limits are the real ones of static.npz, rounded inward.

    The coordinates follow the half-pixel rule: the outer pixel centres widened by half the mean pixel step.
    """
    grid = StaticGrid.load(STATIC_FILE)
    for centres, (low, high) in ((grid.wrf_lats, LAT_RANGE), (grid.wrf_lons, LON_RANGE)):
        half_step = float(np.abs(np.diff(centres)).mean()) / 2
        edge_low, edge_high = float(centres.min()) - half_step, float(centres.max()) + half_step
        assert edge_low <= low < edge_low + BOUND_DECIMALS_TOLERANCE
        assert edge_high - BOUND_DECIMALS_TOLERANCE < high <= edge_high
    lowest = float(grid.dem.min())
    assert lowest <= LOWEST_PIXEL_M < lowest + ELEVATION_TOLERANCE


def test_nearest_pixel_accepts_the_domain_edges_only() -> None:
    """Both ends of LAT_RANGE and LON_RANGE map to the outer pixels; a coordinate just beyond them is rejected."""
    grid = fake_grid()
    assert nearest_pixel(grid, LAT_RANGE[0], LON_RANGE[0]).row == 0
    corner = nearest_pixel(grid, LAT_RANGE[1], LON_RANGE[1])
    assert (corner.row, corner.col) == (69, 34)
    for lat, lon in ((LAT_RANGE[0] - BOUND_DECIMALS_TOLERANCE, LON_RANGE[0]),
                     (LAT_RANGE[1], LON_RANGE[1] + BOUND_DECIMALS_TOLERANCE)):
        with pytest.raises(ValueError, match="outside the model domain"):
            nearest_pixel(grid, lat, lon)


@pytest.mark.parametrize("path", ["point", "recommendations"])
def test_site_endpoints_accept_the_declared_bounds(client: TestClient, forecast_id: str, path: str) -> None:
    """Every end of the declared lat and lon ranges works, and a value just beyond each one answers 422.

    Args:
        client: The test client.
        forecast_id: Id of a stored full-grid forecast for 2024-07-10.
        path: The site endpoint.
    """
    url = f"/v1/forecasts/{forecast_id}/{path}"
    extra = {"activity": "spraying"} if path == "recommendations" else {}
    for lat in LAT_RANGE:
        for lon in LON_RANGE:
            assert client.get(url, params={"lat": lat, "lon": lon, **extra}).status_code == 200
    centre = {"lat": SITES["huaraz"][1], "lon": SITES["huaraz"][2], **extra}
    for name, (low, high) in (("lat", LAT_RANGE), ("lon", LON_RANGE)):
        for value in (low - BOUND_DECIMALS_TOLERANCE, high + BOUND_DECIMALS_TOLERANCE):
            outside = client.get(url, params={**centre, name: value})
            assert outside.status_code == 422 and outside.json()["detail"]["errors"][0].startswith(f"query.{name}: ")


def test_openapi_declares_the_real_limits_and_examples(client: TestClient) -> None:
    """Swagger shows the domain and elevation limits of grid.py, sites inside the domain and usable examples.

    Args:
        client: The test client.
    """
    paths = client.get("/openapi.json").json()["paths"]
    point = {p["name"]: p for p in paths["/v1/forecasts/{forecast_id}/point"]["get"]["parameters"]}
    for name, (low, high) in (("lat", LAT_RANGE), ("lon", LON_RANGE)):
        assert (point[name]["schema"]["minimum"], point[name]["schema"]["maximum"]) == (low, high)
        assert set(point[name]["examples"]) == set(SITES)
        assert all(low <= example["value"] <= high for example in point[name]["examples"].values())
    assert "POST /v1/forecasts" in point["forecast_id"]["description"]
    alerts = {p["name"]: p for p in paths["/v1/forecasts/{forecast_id}/alerts"]["get"]["parameters"]}
    assert alerts["max_elevation_m"]["schema"]["anyOf"][0]["minimum"] == LOWEST_PIXEL_M
    assert all("exclusiveMinimum" not in alerts[name]["schema"] for name in ("frost_c", "wind_ms", "dry_rh"))
    maps = {p["name"]: p for p in paths["/v1/forecasts/{forecast_id}/maps/{variable}.png"]["get"]["parameters"]}
    assert [example["value"] for example in maps["valid_time"]["examples"].values()] == list(EXAMPLE_VALID_TIMES)
    body_examples = paths["/v1/forecasts"]["post"]["requestBody"]["content"]["application/json"]["examples"]
    assert set(body_examples) == set(FORECAST_REQUEST_EXAMPLES)
    assert point["forecast_id"]["examples"]["format"]["value"] == ILLUSTRATIVE_FORECAST_ID
    variable = {p["name"]: p for p in paths["/v1/forecasts/{forecast_id}/maps/{variable}.png"]["get"]["parameters"]}
    assert variable["variable"]["description"].startswith("Map to draw")


def test_openapi_response_examples_match_real_responses(client: TestClient) -> None:
    """The activities example is the real first activity, nulls included, and the links example uses the placeholder id.

    Args:
        client: The test client.
    """
    document = client.get("/openapi.json").json()
    schemas = document["components"]["schemas"]
    real_first = client.get("/v1/activities").json()["activities"][0]
    assert schemas["ActivitiesResponse"]["examples"][0]["activities"][0] == real_first
    assert schemas["ForecastLinks"]["examples"][0]["self"].endswith(f"/v1/forecasts/{ILLUSTRATIVE_FORECAST_ID}")
    assert all("description" in field for field in schemas["ModelCardResponse"]["properties"].values())


def test_single_frame_example_returns_a_context_warning(client: TestClient) -> None:
    """The single-frame POST example of Swagger is accepted, predicts its one target and warns about the context.

    Args:
        client: The test client.
    """
    example = FORECAST_REQUEST_EXAMPLES["single_frame"]["value"]
    created = client.post("/v1/forecasts", json=example)
    assert created.status_code == 201
    payload = created.json()
    assert [frame["valid_time"] for frame in payload["forecasts"]] == example["target_times"]
    assert len(payload["warnings"]) == 1 and "context hour(s) outside the input window" in payload["warnings"][0]
    valid_time = {"valid_time": EXAMPLE_VALID_TIMES[0]}
    assert client.get(f"/v1/forecasts/{payload['forecast_id']}/maps/t.png", params=valid_time).status_code == 200


class ConstantMember:
    """Stands in for a ``UNetMember``: reads only the target hour and predicts one constant everywhere."""

    def __init__(self, name: str, value: float) -> None:
        """Keep the name and the constant.

        Args:
            name: Member name.
            value: Value of every predicted pixel and channel.
        """
        self.name = name
        self.value = value
        self.recipe = InputRecipe(context_offsets=(0,), initial_state=False, derived_fields=False)

    def predict(self, inputs: SeriesInputs, rows: np.ndarray) -> np.ndarray:
        """Predict the constant maps.

        Args:
            inputs: The shared series inputs (unused).
            rows: Frame indices to predict.

        Returns:
            Shape (len(rows), 4, 70, 35), float32.
        """
        return np.full((len(rows), 4, 70, 35), self.value, dtype=np.float32)


class ConstantComponent:
    """Stands in for a linear component or the 00 UTC map: predicts one constant everywhere."""

    def __init__(self, value: float) -> None:
        """Keep the constant.

        Args:
            value: Value of every predicted pixel and channel.
        """
        self.value = value

    def predict(self, series: GfsSeries, rows: np.ndarray) -> np.ndarray:
        """Predict the constant maps.

        Args:
            series: The GFS series (unused).
            rows: Frame indices to predict.

        Returns:
            Shape (len(rows), 4, 70, 35), float32.
        """
        return np.full((len(rows), 4, 70, 35), self.value, dtype=np.float32)


def bundle_ensemble() -> UNetEnsemble:
    """The 28 members of ``unets/members.json`` (names, families and weights) as constant fake networks.

    Returns:
        The ensemble, standard members predicting 10 and initial-condition members 20.
    """
    entries = json.loads(MEMBERS_FILE.read_text())["members"]
    members = [ConstantMember(entry["name"], FAMILY_VALUE[entry["family"]]) for entry in entries]
    weights = np.array([entry["weight"] for entry in entries], dtype=np.float64)
    return UNetEnsemble(members, weights, [entry["family"] for entry in entries], fake_grid())  # type: ignore[arg-type]


def fake_v10b() -> V10bForecaster:
    """The real v10b blend (manifest recipe) over constant fake components.

    Returns:
        The forecaster: U-Nets as in ``bundle_ensemble``, every linear component 30, the 00 UTC map 40.
    """
    linear = ConstantComponent(30.0)
    return V10bForecaster(grid=fake_grid(), manifest=json.loads(MANIFEST_FILE.read_text()), unets=bundle_ensemble(),
                          kernel_ridge=linear, local_mos=linear, day_mos=linear,  # type: ignore[arg-type]
                          utc00_map=ConstantComponent(40.0), frost=FAKE_FROST)  # type: ignore[arg-type]


def constant_series(start: str = "2024-07-09 12:00", hours: int = 49) -> GfsSeries:
    """A GFS series with the constant frames of ``frame()``.

    Args:
        start: Valid time of the first frame (naive UTC).
        hours: Number of frames.

    Returns:
        The series.
    """
    cube = np.array([[frame()[name] for name in ("rh", "t", "u", "v")]] * hours, dtype=np.float32)
    return GfsSeries(times=pd.date_range(start, periods=hours, freq="h"), cube=cube.transpose(0, 2, 3, 1).copy())


def test_forecast_without_mode_is_full_and_unchanged(client: TestClient, forecaster: FakeForecaster,
                                                     repository: MemoryRepository) -> None:
    """A request without mode runs the full model, stores mode full and returns no mode field (body as before).

    Args:
        client: The test client.
        forecaster: The fake model.
        repository: The in-memory repository.
    """
    created = client.post("/v1/forecasts", json=body())
    assert created.status_code == 201 and "mode" not in created.json()
    assert forecaster.modes == [ForecastMode.FULL]
    forecast_id = created.json()["forecast_id"]
    assert repository.records[UUID(forecast_id)].mode is ForecastMode.FULL
    read = client.get(f"/v1/forecasts/{forecast_id}")
    assert read.status_code == 200 and read.content == created.content
    explicit = client.post("/v1/forecasts", json=body(mode="full")).json()
    assert "mode" not in explicit and forecaster.modes[-1] is ForecastMode.FULL


def test_fast_mode_is_run_stored_and_returned(client: TestClient, forecaster: FakeForecaster,
                                              repository: MemoryRepository) -> None:
    """mode fast reaches the model, is stored with the forecast and comes back in the POST and the GET.

    Args:
        client: The test client.
        forecaster: The fake model.
        repository: The in-memory repository.
    """
    created = client.post("/v1/forecasts", json=body(mode="fast", cells=[{"row": 0, "col": 0}]))
    assert created.status_code == 201
    payload = created.json()
    assert payload["mode"] == "fast" and forecaster.modes == [ForecastMode.FAST]
    assert payload["forecasts"][0]["cells"][0]["t"] == pytest.approx(295.0 - 0.0065 * 100.0 - 0.5, abs=1e-3)
    assert repository.records[UUID(payload["forecast_id"])].mode is ForecastMode.FAST
    read = client.get(f"/v1/forecasts/{payload['forecast_id']}", params={"cells": "0:0"}).json()
    assert read["mode"] == "fast" and read["forecasts"] == payload["forecasts"]


def test_unknown_mode_is_rejected(client: TestClient, forecaster: FakeForecaster) -> None:
    """Any mode other than full or fast answers 422 without running the model.

    Args:
        client: The test client.
        forecaster: The fake model.
    """
    response = client.post("/v1/forecasts", json=body(mode="turbo"))
    assert response.status_code == 422 and forecaster.calls == []
    assert response.json()["detail"]["errors"] == ["body.mode: Input should be 'full' or 'fast'"]


def test_model_card_lists_the_modes(client: TestClient) -> None:
    """GET /v1/model exposes the modes from the forecaster, with the default flagged.

    Args:
        client: The test client.
    """
    modes = client.get("/v1/model").json()["modes"]
    assert [(m["name"], m["default"]) for m in modes] == [("full", True), ("fast", False)]
    assert modes[1]["unets"] == [{"name": "a", "family": "standard", "weight": 1.0}]


def test_openapi_offers_the_fast_example(client: TestClient) -> None:
    """The POST body declares mode (default full) and a fast named example.

    Args:
        client: The test client.
    """
    document = client.get("/openapi.json").json()
    request = document["components"]["schemas"]["ForecastRequest"]["properties"]["mode"]
    assert request["default"] == "full"
    assert document["components"]["schemas"]["ForecastMode"]["enum"] == ["full", "fast"]
    examples = document["paths"]["/v1/forecasts"]["post"]["requestBody"]["content"]["application/json"]["examples"]
    assert examples["single_frame_fast"]["value"]["mode"] == "fast"
    assert FORECAST_REQUEST_EXAMPLES["single_frame_fast"]["value"]["mode"] == "fast"


def test_single_frame_fast_example_returns_fast_forecast(client: TestClient, forecaster: FakeForecaster) -> None:
    """The fast Swagger example is accepted and returns a fast forecast with the context warning.

    Args:
        client: The test client.
        forecaster: The fake model.
    """
    response = client.post("/v1/forecasts", json=FORECAST_REQUEST_EXAMPLES["single_frame_fast"]["value"])
    assert response.status_code == 201
    assert response.json()["mode"] == "fast" and len(response.json()["warnings"]) == 1
    assert forecaster.modes == [ForecastMode.FAST]


@pytest.mark.skipif(not MEMBERS_FILE.exists(), reason="artifacts/unets/members.json is not in the repository")
def test_fast_ensemble_keeps_first_members_and_family_split() -> None:
    """fast = first 4 standard + first 4 initial-condition U-Nets of members.json, 0.6 / 0.4 kept, weights sum 1."""
    full = bundle_ensemble()
    fast = full.first_of_each_family(FAST_UNETS_PER_FAMILY)
    entries = json.loads(MEMBERS_FILE.read_text())["members"]
    expected = ([e["name"] for e in entries if e["family"] == "standard"][:FAST_UNETS_PER_FAMILY]
                + [e["name"] for e in entries if e["family"] == "ic"][:FAST_UNETS_PER_FAMILY])
    assert sorted(fast.names) == sorted(expected) and len(fast.names) == 2 * FAST_UNETS_PER_FAMILY
    assert fast.names == [name for name in full.names if name in expected]
    assert fast.family_shares() == pytest.approx(full.family_shares())
    assert full.family_shares() == pytest.approx({"standard": 0.6, "ic": 0.4})
    assert fast.weights.sum() == pytest.approx(1.0)
    assert [fast.members[i] is full.members[full.names.index(name)] for i, name in enumerate(fast.names)] == \
        [True] * len(fast.names)
    with pytest.raises(ValueError):
        full.first_of_each_family(0)


@pytest.mark.skipif(not (MEMBERS_FILE.exists() and MANIFEST_FILE.exists()), reason="bundle metadata missing")
def test_v10b_fast_mode_changes_only_the_unet_share() -> None:
    """With the real recipe, fast and full give the same maps when the families agree; 00 UTC never changes.

    Constant fake U-Nets (standard 10, initial-condition 20) give a U-Net mean of 0.6 x 10 + 0.4 x 20 = 14 in both
    modes, because fast keeps the family split; a member that disagrees inside a family changes only full.
    """
    forecaster = fake_v10b()
    series = constant_series()
    targets = [pd.Timestamp("2024-07-10 00:00"), pd.Timestamp("2024-07-10 12:00")]
    full = forecaster.predict(series, targets)
    fast = forecaster.predict(series, targets, mode=ForecastMode.FAST)
    np.testing.assert_allclose(fast, full, atol=1e-5)
    parts = forecaster.predict_parts(series, np.array([series.row_of(targets[1])]), ForecastMode.FAST)
    np.testing.assert_allclose(parts.unet, 14.0, atol=1e-5)
    last_standard = [i for i, f in enumerate(forecaster.unets.families) if f == "standard"][-1]
    forecaster.unets.members[last_standard].value = 110.0  # not one of the first 4: only full sees it
    changed_full = forecaster.predict(series, targets)
    changed_fast = forecaster.predict(series, targets, mode=ForecastMode.FAST)
    np.testing.assert_allclose(changed_fast, fast, atol=1e-5)
    np.testing.assert_allclose(changed_full[0], full[0], atol=1e-5)
    unet_shift = 0.65 * 0.0375 * 100.0  # unet_share x member weight x change
    np.testing.assert_allclose(changed_full[1, 1:], full[1, 1:] + unet_shift, atol=1e-4)


@pytest.mark.skipif(not (MEMBERS_FILE.exists() and MANIFEST_FILE.exists()), reason="bundle metadata missing")
def test_v10b_model_card_lists_both_modes() -> None:
    """The v10b card validates, keeps the full weights in members and lists 28 and 8 U-Nets in modes."""
    card = ModelDescription.model_validate(fake_v10b().model_card())
    full, fast = card.modes
    assert (full.name, full.default, full.unet_count) == (ForecastMode.FULL, True, 28)
    assert (fast.name, fast.default, fast.unet_count) == (ForecastMode.FAST, False, 2 * FAST_UNETS_PER_FAMILY)
    assert sum(u.weight for u in fast.unets) == pytest.approx(1.0, abs=1e-4)
    assert {u.weight for u in fast.unets if u.family == "standard"} == {0.15}
    assert {u.weight for u in fast.unets if u.family == "ic"} == {0.1}
    weights = {member.name: member.weight for member in card.members}
    assert weights["unet_standard"] == pytest.approx(0.39) and weights["unet_ic"] == pytest.approx(0.26)


def phi(z: float) -> float:
    """Standard normal CDF, written independently of the service code.

    Args:
        z: The standardised value.

    Returns:
        P(Z <= z).
    """
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def fake_t_c(forecaster: FakeForecaster, hour: int) -> np.ndarray:
    """Temperature in °C of the fake forecast at one UTC hour.

    Args:
        forecaster: The fake model.
        hour: UTC hour of the target.

    Returns:
        Shape (70, 35), float64.
    """
    return fake_fields(forecaster.grid, hour)[1].astype(np.float64) - KELVIN


def test_frost_probability_formula() -> None:
    """p is 0.5 at the threshold, Phi(1) one sigma colder, symmetric around the threshold and falls with T."""
    sigma, threshold = 0.8, 2.0
    t_k = KELVIN + threshold + np.array([-2 * sigma, -sigma, 0.0, sigma, 2 * sigma])
    p = frost_probability(t_k, threshold, sigma)
    assert p.dtype == np.float64 and p.shape == (5,)
    assert p[2] == pytest.approx(0.5, abs=1e-12)
    assert p[1] == pytest.approx(phi(1.0), abs=1e-12) and p[0] == pytest.approx(phi(2.0), abs=1e-12)
    assert p + p[::-1] == pytest.approx(np.ones(5), abs=1e-12)
    assert np.all(np.diff(p) < 0)
    extremes = frost_probability(np.array([KELVIN - 40.0, KELVIN + 40.0]), 0.0, sigma)
    assert extremes.tolist() == [1.0, 0.0]


@pytest.mark.skipif(not FROST_FILE.exists(), reason="artifacts/frost_sigma.json is not in the repository")
def test_frost_calibration_file_is_the_single_sigma_gaussian() -> None:
    """The bundle file loads as one positive sigma for 0 and 2 °C; other layouts and a zero sigma are refused."""
    raw = json.loads(FROST_FILE.read_text())
    calibration = FrostCalibration.load(FROST_FILE)
    assert calibration.sigma_k == raw["sigma_k"]["all"] and calibration.sigma_k > 0
    assert calibration.thresholds_c == (0.0, 2.0)
    assert (calibration.fitted_on, calibration.checked_on) == ("near", "far")
    assert f"sigma_k = {calibration.sigma_k:g} K" in calibration.method()
    with pytest.raises(ValueError, match="frost calibration is supported"):
        FrostCalibration.from_dict({**raw, "layout": "per_hour"})
    with pytest.raises(ValueError, match="positive"):
        FrostCalibration.from_dict({**raw, "sigma_k": {"all": 0.0}})


def test_frost_area_summary(client: TestClient, forecast_id: str, forecaster: FakeForecaster) -> None:
    """Every hour gets the share with p >= 0.5, the expected frozen share and the coldest pixel, from the stored T.

    Args:
        client: The test client.
        forecast_id: Id of a stored full-grid forecast for 2024-07-10.
        forecaster: The fake model.
    """
    response = client.get(f"/v1/forecasts/{forecast_id}/frost")
    assert response.status_code == 200
    payload = response.json()
    FrostResponse.model_validate(payload)
    assert payload["threshold_c"] == 0.0 and payload["decision_p"] == 0.5
    assert payload["calibration"] == {"sigma_k": 1.0, "calibrated_thresholds_c": [0.0, 2.0], "fitted_on": "near",
                                      "checked_on": "far"}
    assert payload["method"].startswith("p = Phi((threshold_c - T_c) / sigma_k)")
    assert "location" not in payload and len(payload["times"]) == len(WINDOW_TARGETS)
    for entry, target in zip(payload["times"], WINDOW_TARGETS, strict=True):
        t_c = fake_t_c(forecaster, int(target[11:13]))
        frozen = int((t_c <= 0.0).sum())
        assert entry["valid_time"].replace("+00:00", "Z") == target
        assert entry["pixels"] == frozen and entry["area_pct"] == round(100 * frozen / 2450, 2)
        expected = 100 * np.mean([phi(-value) for value in t_c.ravel()])
        assert entry["expected_area_pct"] == pytest.approx(expected, abs=0.006)
        assert entry["max_pixel"]["elevation_m"] == 4230.0 and (entry["max_pixel"]["row"], entry["max_pixel"]["col"]) \
            == (69, 34)
        assert entry["max_p"] == round(phi(-float(t_c[69, 34])), 3)
        assert "point" not in entry and "cells" not in entry
    risk = client.get(f"/v1/forecasts/{forecast_id}/frost", params={"threshold_c": 2}).json()
    assert risk["threshold_c"] == 2.0
    assert all(r["pixels"] > f["pixels"] for r, f in zip(risk["times"], payload["times"], strict=True))
    # At 5 °C many pixels are so cold that p is exactly 1: max_pixel must still be the coldest one.
    warm = client.get(f"/v1/forecasts/{forecast_id}/frost", params={"threshold_c": 5}).json()["times"][0]
    assert int((frost_probability(fake_t_c(forecaster, 0) + KELVIN, 5.0, 1.0) == 1.0).sum()) > 1
    assert (warm["max_pixel"]["row"], warm["max_pixel"]["col"], warm["max_p"]) == (69, 34, 1.0)


def test_frost_cells_and_site(client: TestClient, forecast_id: str, forecaster: FakeForecaster) -> None:
    """Cells use the row:col syntax of the forecast GET and the site uses the nearest pixel, as the point endpoint.

    Args:
        client: The test client.
        forecast_id: Id of a stored full-grid forecast for 2024-07-10.
        forecaster: The fake model.
    """
    params = {"threshold_c": 2, "cells": "60:5,35:17,60:5", **lat_lon(forecaster, 60, 5)}
    payload = client.get(f"/v1/forecasts/{forecast_id}/frost", params=params).json()
    point = client.get(f"/v1/forecasts/{forecast_id}/point", params=lat_lon(forecaster, 60, 5)).json()
    assert payload["location"] == point["location"]
    for entry, target in zip(payload["times"], WINDOW_TARGETS, strict=True):
        t_c = fake_t_c(forecaster, int(target[11:13]))
        assert [(c["row"], c["col"]) for c in entry["cells"]] == [(35, 17), (60, 5)]
        high = entry["cells"][1]
        assert high["elevation_m"] == 3200.0 and high["t_c"] == round(float(t_c[60, 5]), 2)
        assert high["p"] == round(phi(2.0 - float(t_c[60, 5])), 3)
        assert entry["point"] == {"t_c": high["t_c"], "p": high["p"]}
    # At 3200 m the fake temperature is 1.05 °C - 0.1 °C per UTC hour: p(T < 2 °C) grows through the day.
    assert payload["times"][0]["cells"][1]["p"] == round(phi(2.0 - 1.05), 3)


def test_frost_errors(client: TestClient, forecast_id: str, forecaster: FakeForecaster) -> None:
    """Thresholds outside -5..5, a lone coordinate, bad cells and unknown forecasts are rejected.

    Args:
        client: The test client.
        forecast_id: Id of a stored full-grid forecast for 2024-07-10.
        forecaster: The fake model.
    """
    url = f"/v1/forecasts/{forecast_id}/frost"
    for threshold in FROST_THRESHOLD_RANGE:
        assert client.get(url, params={"threshold_c": threshold}).status_code == 200
    high = client.get(url, params={"threshold_c": FROST_THRESHOLD_RANGE[1] + 0.1})
    assert high.status_code == 422
    assert high.json()["detail"]["errors"] == [f"query.threshold_c: Input should be less than or equal to "
                                               f"{FROST_THRESHOLD_RANGE[1]:g}"]
    lone = client.get(url, params={"lat": lat_lon(forecaster, 35, 17)["lat"]})
    assert lone.status_code == 422 and lone.json()["detail"] == {
        "message": "lat and lon must be sent together", "errors": ["query.lon: Field required when lat is sent"]}
    assert client.get(url, params={"lat": -12.0, "lon": -77.5}).status_code == 422
    cells = client.get(url, params={"cells": "70:0"})
    assert cells.status_code == 422 and cells.json()["detail"]["message"] == "Invalid cells"
    assert client.get(f"/v1/forecasts/{uuid4()}/frost").status_code == 404
    png = client.get(f"{url}.png", params={"valid_time": "2024-07-10T01:00:00Z"})
    assert png.status_code == 422 and png.json()["detail"]["message"].startswith("The forecast has no valid_time")
    assert client.get(f"{url}.png", params={"threshold_c": -5.5}).status_code == 422


def test_frost_png(client: TestClient, forecast_id: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """The frost map is a cacheable PNG per hour and threshold; a 304 does not draw it.

    Args:
        client: The test client.
        forecast_id: Id of a stored full-grid forecast for 2024-07-10.
        monkeypatch: Pytest monkeypatch fixture.
    """
    url = f"/v1/forecasts/{forecast_id}/frost.png"
    first = client.get(url, params={"valid_time": "2024-07-10T12:00:00Z"})
    assert first.status_code == 200
    assert first.headers["content-type"] == "image/png" and first.content.startswith(b"\x89PNG")
    other = client.get(url, params={"valid_time": "2024-07-10T12:00:00Z", "threshold_c": 2})
    assert other.status_code == 200 and other.headers["etag"] != first.headers["etag"]
    assert client.get(url).status_code == 200
    monkeypatch.setattr(handlers, "render_probability_map", no_render)
    again = client.get(url, params={"valid_time": "2024-07-10T12:00:00Z"},
                       headers={"If-None-Match": first.headers["etag"]})
    assert again.status_code == 304


def test_openapi_declares_the_frost_parameters(client: TestClient) -> None:
    """Swagger shows the threshold bounds and default, the cells syntax and the site examples of the frost endpoints.

    Args:
        client: The test client.
    """
    paths = client.get("/openapi.json").json()["paths"]
    frost = {p["name"]: p for p in paths["/v1/forecasts/{forecast_id}/frost"]["get"]["parameters"]}
    threshold = frost["threshold_c"]["schema"]
    assert (threshold["minimum"], threshold["maximum"], threshold["default"]) == (*FROST_THRESHOLD_RANGE, 0.0)
    assert [e["value"] for e in frost["threshold_c"]["examples"].values()] == [0.0, 2.0]
    assert set(frost) == {"forecast_id", "threshold_c", "cells", "lat", "lon"}
    assert not frost["lat"]["required"] and set(frost["lat"]["examples"]) == set(SITES)
    assert frost["lat"]["schema"]["anyOf"][0]["minimum"] == LAT_RANGE[0]
    image = {p["name"]: p for p in paths["/v1/forecasts/{forecast_id}/frost.png"]["get"]["parameters"]}
    assert set(image) == {"forecast_id", "valid_time", "threshold_c"}
    responses = paths["/v1/forecasts/{forecast_id}/frost.png"]["get"]["responses"]
    assert "image/png" in responses["200"]["content"]


@pytest.mark.skipif(not FROST_RECORDING.exists(), reason="the frost recording is not in the repository")
def test_frost_openapi_example_is_the_recorded_response(client: TestClient) -> None:
    """The FrostResponse example of Swagger is the recorded container response with times cut to 06 and 09 UTC.

    Args:
        client: The test client.
    """
    recorded = json.loads(FROST_RECORDING.read_text())["body"]
    example = client.get("/openapi.json").json()["components"]["schemas"]["FrostResponse"]["examples"][0]
    kept = {"2024-07-10T06:00:00Z", "2024-07-10T09:00:00Z"}
    expected = {**recorded, "forecast_id": ILLUSTRATIVE_FORECAST_ID,
                "times": [entry for entry in recorded["times"] if entry["valid_time"] in kept]}
    assert example == expected
