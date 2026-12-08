"""End-to-end tests against a running model API (the Docker container or any deployment).

They send the real example request (49 GFS frames around 2024-07-10), compare the returned maps with the v10b Kaggle
submission, walk every link of the forecast and finally delete what they created. They need the API at ``API_URL``
(default ``http://localhost:8000``) with the model loaded and the database reachable; the comparison also reads
``submissions/final_blend_v10b_mix8_day_w13_fields.npz`` from the repository (the service never does).

Run from the repository root:
    API_URL=http://localhost:8000 python -m pytest backend/app_model/tests/functional -q -s

``LIVE_CORS_ORIGIN`` (default ``http://localhost:3000``) is the browser origin the server is expected to allow;
set it to an empty string when the server runs without ``CORS_ORIGINS``.
"""

from __future__ import annotations

import json
import math
import os
import statistics
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx
import numpy as np
import pytest

API_URL = os.environ.get("API_URL", "http://localhost:8000").rstrip("/")
CORS_ORIGIN = os.environ.get("LIVE_CORS_ORIGIN", "http://localhost:3000")
APP_ROOT = Path(__file__).resolve().parents[2]
REQUEST_FILE = APP_ROOT / "examples" / "request_example.json"
SUBMISSION_FILE = APP_ROOT.parent / "submissions" / "final_blend_v10b_mix8_day_w13_fields.npz"
VARIABLES = ("rh", "t", "u", "v")
TOLERANCE = {"rh": 0.05, "t": 0.01, "u": 0.01, "v": 0.01}
WRF_ROWS, WRF_COLS = 70, 35
EXPECTED_TARGETS = [f"2024-07-10T{hour:02d}:00:00Z" for hour in range(0, 24, 3)] + ["2024-07-11T00:00:00Z"]
ACTIVITIES = {"spraying", "frost_protection", "mountaineering", "drone_flight", "crop_drying", "outdoor_works"}
ALERT_LEVELS = ["none", "low", "moderate", "high"]
STATUSES = {"good", "fair", "poor"}
IMMUTABLE = "public, max-age=31536000, immutable"
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
MIN_PNG_BYTES = 10_000
LIMA_OFFSET = timedelta(hours=-5)
SITE_CELLS = [(35, 17), (10, 5)]
FROST_RISK_C = 2.0
FROST_P_TOLERANCE = 0.0015
FROST_T_ROUNDING_K = 0.0005


@dataclass
class LiveForecast:
    """The forecast created by the module and what the tests measured on it.

    Attributes:
        body: JSON body of the 201 response.
        headers: Headers of the 201 response.
        seconds: Wall time of the POST seen by the client.
        deleted: Whether ``test_delete_forecast`` already removed it.
        png_seconds: Wall time of every PNG download.
    """

    body: dict[str, Any]
    headers: httpx.Headers
    seconds: float
    deleted: bool = False
    png_seconds: list[float] = field(default_factory=list)

    @property
    def forecast_id(self) -> str:
        """Identifier of the forecast.

        Returns:
            The UUID as a string.
        """
        return str(self.body["forecast_id"])

    @property
    def path(self) -> str:
        """Path of the stored forecast.

        Returns:
            ``/v1/forecasts/{id}``.
        """
        return f"/v1/forecasts/{self.forecast_id}"


def parse_time(value: str) -> datetime:
    """Parse an ISO 8601 timestamp of the API.

    Args:
        value: Timestamp with ``Z`` or an explicit offset.

    Returns:
        The aware datetime.
    """
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def load_request() -> dict[str, Any]:
    """Read the example request.

    Returns:
        The ``POST /v1/forecasts`` body of the 2024-07-10 window (49 frames).
    """
    return json.loads(REQUEST_FILE.read_text())


def report(name: str, value: float, unit: str) -> None:
    """Show a measurement in the pytest output (visible with ``-s``).

    Args:
        name: What was measured.
        value: The measured value.
        unit: Its unit.
    """
    print(f"[live] {name}: {value:.1f} {unit}")


def path_and_query(url: str) -> str:
    """Strip the scheme and host of an absolute link so it can be requested through the client.

    Args:
        url: Absolute URL returned by the API.

    Returns:
        The path with its query string.

    Raises:
        AssertionError: When the link does not point at ``API_URL``.
    """
    assert url.startswith(API_URL), f"{url} does not start with {API_URL}"
    return url[len(API_URL):]


def assert_png(response: httpx.Response) -> None:
    """Check that a response is a real PNG image.

    Args:
        response: Response of a map link.

    Raises:
        AssertionError: When the status, media type, signature or size is wrong.
    """
    assert response.status_code == 200, response.text
    assert response.headers["content-type"] == "image/png"
    assert response.content[:8] == PNG_MAGIC and len(response.content) > MIN_PNG_BYTES


def assert_cached(client: httpx.Client, url: str, params: dict[str, Any] | None = None) -> None:
    """Check the immutable cache headers of a GET and its 304 answer to a matching If-None-Match.

    Args:
        client: The HTTP client.
        url: Path to read.
        params: Query parameters.

    Raises:
        AssertionError: When a header or a status is wrong.
    """
    first = client.get(url, params=params)
    assert first.status_code == 200, first.text
    etag = first.headers["etag"]
    assert first.headers["cache-control"] == IMMUTABLE and etag.startswith('"')
    again = client.get(url, params=params, headers={"If-None-Match": etag})
    assert again.status_code == 304 and again.content == b""
    assert again.headers["etag"] == etag and again.headers["cache-control"] == IMMUTABLE
    weak = client.get(url, params=params, headers={"If-None-Match": f'"stale", W/{etag}'})
    assert weak.status_code == 304
    assert client.get(url, params=params, headers={"If-None-Match": '"stale"'}).status_code == 200


def site(model: dict[str, Any], row: int, col: int) -> dict[str, float]:
    """Coordinates of the centre of a WRF pixel.

    Args:
        model: Body of ``GET /v1/model``.
        row: WRF row (0 = south).
        col: WRF column (0 = west).

    Returns:
        Query parameters ``lat`` and ``lon``.
    """
    grid = model["output"]["grid"]
    return {"lat": grid["lats"][row], "lon": grid["lons"][col]}


@pytest.fixture(scope="module")
def client() -> Iterator[httpx.Client]:
    """HTTP client bound to the running API.

    Yields:
        The client; it is closed after the module.
    """
    with httpx.Client(base_url=API_URL, timeout=180.0) as http:
        yield http


@pytest.fixture(scope="module")
def model(client: httpx.Client) -> dict[str, Any]:
    """Read the model card once.

    Args:
        client: The HTTP client.

    Returns:
        Body of ``GET /v1/model``.
    """
    response = client.get("/v1/model")
    assert response.status_code == 200, response.text
    return response.json()


@pytest.fixture(scope="module")
def forecast(client: httpx.Client) -> Iterator[LiveForecast]:
    """Create the example forecast once and make sure it is deleted after the module.

    Args:
        client: The HTTP client.

    Yields:
        The created forecast.
    """
    started = time.perf_counter()
    response = client.post("/v1/forecasts", json=load_request())
    seconds = time.perf_counter() - started
    assert response.status_code == 201, response.text
    created = LiveForecast(body=response.json(), headers=response.headers, seconds=seconds)
    yield created
    if not created.deleted:
        client.delete(created.path)
    if created.png_seconds:
        report("PNG download median", 1000 * statistics.median(created.png_seconds), "ms")
        report("PNG download max", 1000 * max(created.png_seconds), "ms")


def test_health(client: httpx.Client) -> None:
    """The model is loaded and the database answers.

    Args:
        client: The HTTP client.
    """
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model_loaded": True, "database": "ok"}


def test_model_card(model: dict[str, Any]) -> None:
    """The model card describes the v10b ensemble, the GFS input and the WRF output.

    Args:
        model: Body of ``GET /v1/model``.
    """
    assert model["name"] == "jadnet-v10b" and model["kaggle_public_score"] == pytest.approx(0.52618)
    assert model["members"] and all(member["weight"] > 0 for member in model["members"])
    assert model["input"]["grid"]["rows"] == 17 and model["input"]["grid"]["cols"] == 13
    assert [variable["name"] for variable in model["input"]["variables"]] == list(VARIABLES)
    assert model["input"]["max_frames"] == 96 and model["input"]["target_hours_utc"] == list(range(0, 24, 3))
    grid = model["output"]["grid"]
    assert (grid["rows"], grid["cols"], len(grid["lats"]), len(grid["lons"])) == (WRF_ROWS, WRF_COLS, WRF_ROWS,
                                                                                  WRF_COLS)


def test_activities(client: httpx.Client) -> None:
    """The catalogue lists the six activities, each with rules whose bounds are ordered.

    Args:
        client: The HTTP client.
    """
    response = client.get("/v1/activities")
    assert response.status_code == 200
    activities = response.json()["activities"]
    assert {activity["id"] for activity in activities} == ACTIVITIES
    for activity in activities:
        assert activity["name"] and activity["rules"]
        for rule in activity["rules"]:
            if rule["ideal_min"] is not None and rule["tolerated_min"] is not None:
                assert rule["tolerated_min"] <= rule["ideal_min"]
            if rule["ideal_max"] is not None and rule["tolerated_max"] is not None:
                assert rule["ideal_max"] <= rule["tolerated_max"]


def test_create_forecast(forecast: LiveForecast) -> None:
    """The example request gives the 9 targets with full context, a Location header and absolute links.

    Fields whose value is None (``cells`` of a full-grid forecast) are left out of the body.

    Args:
        forecast: The created forecast.
    """
    body = forecast.body
    report("POST /v1/forecasts wall time", 1000 * forecast.seconds, "ms")
    report("POST /v1/forecasts latency_ms (server)", body["latency_ms"], "ms")
    assert forecast.headers["location"] == forecast.path
    assert forecast.headers["cache-control"] == "no-store" and "etag" not in forecast.headers
    assert body["warnings"] == [] and body["client_reference"] == "example-2024-07-10"
    assert body["model"]["name"] == "jadnet-v10b" and body["input"]["hours"] == 49
    assert [frame["valid_time"] for frame in body["forecasts"]] == EXPECTED_TARGETS
    for frame in body["forecasts"]:
        assert "cells" not in frame
        for name in VARIABLES:
            values = np.asarray(frame["grid"][name])
            assert values.shape == (WRF_ROWS, WRF_COLS) and np.isfinite(values).all()
            assert frame["summary"][name]["min"] == pytest.approx(values.min(), abs=1e-3)
            assert frame["summary"][name]["max"] == pytest.approx(values.max(), abs=1e-3)
    links = body["links"]
    assert links["self"] == f"{API_URL}{forecast.path}"
    assert [entry["valid_time"] for entry in links["maps"]] == EXPECTED_TARGETS
    assert links["activities"] == f"{API_URL}/v1/activities"
    for template in ("point", "recommendations"):
        assert links[template].startswith(f"{API_URL}{forecast.path}/") and "{lat}" in links[template]


def test_matches_kaggle_submission(forecast: LiveForecast) -> None:
    """The full-grid maps reproduce the v10b submission (RH within 0.05 %, T, U, V within 0.01).

    Args:
        forecast: The created forecast.
    """
    if not SUBMISSION_FILE.exists():
        pytest.skip(f"{SUBMISSION_FILE.name} is not in this repository (it comes from training/, see training/README.md)")
    with np.load(SUBMISSION_FILE) as reference:
        times = [str(value) for value in reference["times"]]
        blend = reference["blend"]
    compared = 0
    for frame in forecast.body["forecasts"]:
        key = parse_time(frame["valid_time"]).strftime("%Y%m%d%H")
        if key not in times:
            continue
        returned = np.array([frame["grid"][name] for name in VARIABLES], dtype=np.float32)
        worst = np.abs(returned - blend[times.index(key)]).max(axis=(1, 2))
        print(f"[live] {frame['valid_time']} max |diff| " + " ".join(
            f"{name}={value:.4f}" for name, value in zip(VARIABLES, worst, strict=True)))
        for name, value in zip(VARIABLES, worst, strict=True):
            assert value <= TOLERANCE[name], f"{frame['valid_time']} {name}: {value}"
        compared += 1
    assert compared >= 8


def test_read_forecast_equals_creation(client: httpx.Client, forecast: LiveForecast) -> None:
    """Reading the stored forecast returns the body of the POST.

    Args:
        client: The HTTP client.
        forecast: The created forecast.
    """
    response = client.get(forecast.path)
    assert response.status_code == 200
    assert response.json() == forecast.body


def test_read_forecast_cells(client: httpx.Client, forecast: LiveForecast) -> None:
    """Reading selected cells returns the same values as the full grid at those cells, sorted row by row.

    Args:
        client: The HTTP client.
        forecast: The created forecast.
    """
    cells = ",".join(f"{row}:{col}" for row, col in SITE_CELLS)
    response = client.get(forecast.path, params={"cells": cells})
    assert response.status_code == 200
    body = response.json()
    assert "grid" not in body
    for full, frame in zip(forecast.body["forecasts"], body["forecasts"], strict=True):
        assert "grid" not in frame and frame["valid_time"] == full["valid_time"]
        assert [(cell["row"], cell["col"]) for cell in frame["cells"]] == sorted(SITE_CELLS)
        for cell in frame["cells"]:
            for name in VARIABLES:
                assert cell[name] == pytest.approx(full["grid"][name][cell["row"]][cell["col"]], abs=1e-3)
    bad = client.get(forecast.path, params={"cells": "70:0"})
    assert bad.status_code == 422


def test_fast_mode(client: httpx.Client, forecast: LiveForecast, model: dict[str, Any]) -> None:
    """mode fast runs the 8 U-Nets listed in the model card, is stored and returned, and keeps 00 UTC unchanged.

    The full forecast of the module has no mode field. The fast forecast has the same valid times; its 00 UTC values
    (the mix8 map, no U-Nets) equal those of the full forecast. It is deleted at the end.

    Args:
        client: The HTTP client.
        forecast: The full forecast of the module.
        model: Body of ``GET /v1/model``.
    """
    modes = {mode["name"]: mode for mode in model["modes"]}
    assert modes["full"]["default"] is True and modes["full"]["unet_count"] == 28
    assert modes["fast"]["default"] is False and modes["fast"]["unet_count"] == 8
    assert sum(unet["weight"] for unet in modes["fast"]["unets"]) == pytest.approx(1.0, abs=1e-4)
    assert "mode" not in forecast.body
    cells = [{"row": row, "col": col} for row, col in SITE_CELLS]
    response = client.post("/v1/forecasts", json={**load_request(), "mode": "fast", "cells": cells})
    assert response.status_code == 201, response.text
    fast = response.json()
    path = f"/v1/forecasts/{fast['forecast_id']}"
    try:
        report("POST /v1/forecasts fast latency_ms (server)", fast["latency_ms"], "ms")
        assert fast["mode"] == "fast" and fast["warnings"] == []
        assert [frame["valid_time"] for frame in fast["forecasts"]] == EXPECTED_TARGETS
        for full_frame, frame in zip(forecast.body["forecasts"], fast["forecasts"], strict=True):
            if frame["valid_time"].endswith("T00:00:00Z"):
                for cell in frame["cells"]:
                    for name in VARIABLES:
                        assert cell[name] == full_frame["grid"][name][cell["row"]][cell["col"]]
        stored = client.get(path, params={"cells": ",".join(f"{row}:{col}" for row, col in SITE_CELLS)})
        assert stored.status_code == 200 and stored.json()["mode"] == "fast"
        assert stored.json()["forecasts"] == fast["forecasts"]
    finally:
        assert client.delete(path).status_code == 204


def test_map_links_are_pngs(client: httpx.Client, forecast: LiveForecast) -> None:
    """Every map link of the forecast returns a PNG image.

    Args:
        client: The HTTP client.
        forecast: The created forecast.
    """
    for entry in forecast.body["links"]["maps"]:
        for variable in ("rh", "t", "wind"):
            started = time.perf_counter()
            response = client.get(path_and_query(entry[variable]))
            forecast.png_seconds.append(time.perf_counter() - started)
            assert_png(response)


def test_point_series(client: httpx.Client, forecast: LiveForecast, model: dict[str, Any]) -> None:
    """The site series follows the nearest pixel through every forecast hour, with consistent derived values.

    Args:
        client: The HTTP client.
        forecast: The created forecast.
        model: Body of ``GET /v1/model``.
    """
    row, col = SITE_CELLS[0]
    url = forecast.body["links"]["point"].format(**site(model, row, col))
    response = client.get(path_and_query(url))
    assert response.status_code == 200, response.text
    body = response.json()
    location = body["location"]
    assert (location["row"], location["col"]) == (row, col) and location["distance_km"] < 0.1
    assert [entry["valid_time"] for entry in body["series"]] == EXPECTED_TARGETS
    for entry, frame in zip(body["series"], forecast.body["forecasts"], strict=True):
        grid = frame["grid"]
        assert entry["t_k"] == pytest.approx(grid["t"][row][col], abs=1e-2)
        assert entry["rh"] == pytest.approx(grid["rh"][row][col], abs=0.051)
        assert entry["t_c"] == pytest.approx(entry["t_k"] - 273.15, abs=1e-2)
        assert entry["wind_speed_ms"] == pytest.approx(math.hypot(entry["u"], entry["v"]), abs=1e-2)
        assert entry["dew_point_c"] <= entry["t_c"] + 1e-2 and 0 <= entry["wind_direction_deg"] < 360


def test_alerts(client: httpx.Client, forecast: LiveForecast) -> None:
    """Alerts cover every forecast hour with consistent pixel counts and levels.

    Args:
        client: The HTTP client.
        forecast: The created forecast.
    """
    response = client.get(path_and_query(forecast.body["links"]["alerts"]))
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["pixels_considered"] == WRF_ROWS * WRF_COLS
    assert [entry["valid_time"] for entry in body["times"]] == EXPECTED_TARGETS
    levels = []
    for entry in body["times"]:
        levels.append(ALERT_LEVELS.index(entry["level"]))
        for hazard in ("frost", "strong_wind", "dry_air"):
            summary = entry[hazard]
            assert 0 <= summary["pixels"] <= body["pixels_considered"]
            assert summary["area_pct"] == pytest.approx(100 * summary["pixels"] / body["pixels_considered"], abs=0.1)
            assert (summary["worst"] is None) == (summary["pixels"] == 0)
    assert body["overall_level"] == ALERT_LEVELS[max(levels)]
    low = client.get(f"{forecast.path}/alerts", params={"max_elevation_m": 4000})
    assert low.status_code == 200 and 0 < low.json()["pixels_considered"] < body["pixels_considered"]


@pytest.mark.parametrize("activity", sorted(ACTIVITIES))
def test_recommendations(client: httpx.Client, forecast: LiveForecast, model: dict[str, Any], activity: str) -> None:
    """Every activity gets one scored entry per forecast hour, windows of good or fair hours and the poor hours.

    Args:
        client: The HTTP client.
        forecast: The created forecast.
        model: Body of ``GET /v1/model``.
        activity: Activity identifier.
    """
    url = forecast.body["links"]["recommendations"].format(activity=activity, **site(model, *SITE_CELLS[0]))
    response = client.get(path_and_query(url))
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["activity"]["id"] == activity and body["summary"] and body["method"]
    assert [entry["valid_time"] for entry in body["times"]] == EXPECTED_TARGETS
    for entry in body["times"]:
        assert entry["status"] in STATUSES and 0 <= entry["score"] <= 1 and entry["reasons"]
        assert (entry["status"] == "poor") == (entry["score"] == 0)
        assert parse_time(entry["local_time"]) == parse_time(entry["valid_time"])
        assert parse_time(entry["local_time"]).utcoffset() == LIMA_OFFSET
    poor = [entry["valid_time"] for entry in body["times"] if entry["status"] == "poor"]
    assert [entry["valid_time"] for entry in body["avoid"]] == poor
    for window in body["best_windows"]:
        assert window["quality"] in {"good", "fair"} and 1 <= window["slots"] <= len(EXPECTED_TARGETS)
        assert parse_time(window["start"]) <= parse_time(window["end"])
    if activity == "frost_protection" and body["act_before"] is not None:
        assert parse_time(body["act_before_local"]) == parse_time(body["act_before"])
    if activity != "frost_protection":
        assert body["act_before"] is None


def frost_p(threshold_c: float, t_k: float, sigma_k: float) -> float:
    """Frost probability recomputed from a returned temperature.

    Args:
        threshold_c: Frost threshold in °C.
        t_k: Temperature in K, as returned by the forecast body.
        sigma_k: Sigma reported by the frost response.

    Returns:
        P(T < threshold_c).
    """
    return 0.5 * (1.0 + math.erf((threshold_c - (t_k - 273.15)) / sigma_k / math.sqrt(2.0)))


def test_frost_probability(client: httpx.Client, forecast: LiveForecast, model: dict[str, Any]) -> None:
    """The frost probability follows the stored T maps: counts, coldest pixel, cells and site, and a PNG per hour.

    Args:
        client: The HTTP client.
        forecast: The created forecast.
        model: Body of ``GET /v1/model``.
    """
    row, col = SITE_CELLS[0]
    cells = ",".join(f"{r}:{c}" for r, c in SITE_CELLS)
    response = client.get(f"{forecast.path}/frost", params={"threshold_c": FROST_RISK_C, "cells": cells,
                                                             **site(model, row, col)})
    assert response.status_code == 200, response.text
    body = response.json()
    sigma = body["calibration"]["sigma_k"]
    assert sigma > 0 and body["threshold_c"] == FROST_RISK_C and body["decision_p"] == 0.5
    assert (body["location"]["row"], body["location"]["col"]) == (row, col)
    assert [entry["valid_time"] for entry in body["times"]] == EXPECTED_TARGETS
    for entry, frame in zip(body["times"], forecast.body["forecasts"], strict=True):
        t_c = np.asarray(frame["grid"]["t"], dtype=np.float64) - 273.15
        assert (t_c < FROST_RISK_C - FROST_T_ROUNDING_K).sum() <= entry["pixels"] <= (
            t_c <= FROST_RISK_C + FROST_T_ROUNDING_K).sum()
        assert entry["area_pct"] == pytest.approx(100 * entry["pixels"] / (WRF_ROWS * WRF_COLS), abs=0.006)
        coldest = np.unravel_index(int(t_c.argmin()), t_c.shape)
        assert (entry["max_pixel"]["row"], entry["max_pixel"]["col"]) == tuple(int(i) for i in coldest)
        assert 0 <= entry["expected_area_pct"] <= 100 and 0 <= entry["max_p"] <= 1
        assert [(cell["row"], cell["col"]) for cell in entry["cells"]] == sorted(SITE_CELLS)
        for cell in entry["cells"]:
            expected = frost_p(FROST_RISK_C, frame["grid"]["t"][cell["row"]][cell["col"]], sigma)
            assert cell["p"] == pytest.approx(expected, abs=FROST_P_TOLERANCE)
        assert entry["point"]["p"] == pytest.approx(frost_p(FROST_RISK_C, frame["grid"]["t"][row][col], sigma),
                                                    abs=FROST_P_TOLERANCE)
    for valid_time in EXPECTED_TARGETS[3:5]:
        assert_png(client.get(f"{forecast.path}/frost.png", params={"valid_time": valid_time}))
    lone = client.get(f"{forecast.path}/frost", params={"lat": site(model, row, col)["lat"]})
    assert lone.status_code == 422 and lone.json()["detail"]["message"] == "lat and lon must be sent together"


def test_cache_headers(client: httpx.Client, forecast: LiveForecast, model: dict[str, Any]) -> None:
    """Every stored-forecast GET is immutable with an ETag and answers 304 to a matching If-None-Match.

    Args:
        client: The HTTP client.
        forecast: The created forecast.
        model: Body of ``GET /v1/model``.
    """
    coordinates = site(model, *SITE_CELLS[0])
    assert_cached(client, forecast.path)
    assert_cached(client, f"{forecast.path}/maps/t.png", {"valid_time": EXPECTED_TARGETS[2]})
    assert_cached(client, f"{forecast.path}/point", coordinates)
    assert_cached(client, f"{forecast.path}/alerts")
    assert_cached(client, f"{forecast.path}/recommendations", {"activity": "spraying", **coordinates})
    assert_cached(client, f"{forecast.path}/frost", {"threshold_c": FROST_RISK_C, **coordinates})
    assert_cached(client, f"{forecast.path}/frost.png", {"valid_time": EXPECTED_TARGETS[4]})


def test_cors_preflight(client: httpx.Client, forecast: LiveForecast) -> None:
    """A browser on the allowed origin may call the API and read Location and ETag.

    Args:
        client: The HTTP client.
        forecast: The created forecast.
    """
    if not CORS_ORIGIN:
        pytest.skip("LIVE_CORS_ORIGIN is empty: the server is expected to run without CORS")
    preflight = client.options("/v1/forecasts", headers={"Origin": CORS_ORIGIN,
                                                         "Access-Control-Request-Method": "POST",
                                                         "Access-Control-Request-Headers": "content-type"})
    assert preflight.status_code == 200, preflight.text
    assert preflight.headers["access-control-allow-origin"] in {CORS_ORIGIN, "*"}
    assert "POST" in preflight.headers["access-control-allow-methods"]
    read = client.get(forecast.path, headers={"Origin": CORS_ORIGIN})
    assert read.headers["access-control-allow-origin"] in {CORS_ORIGIN, "*"}
    exposed = {name.strip().lower() for name in read.headers["access-control-expose-headers"].split(",")}
    assert {"location", "etag"} <= exposed
    foreign = client.options("/v1/forecasts", headers={"Origin": "http://evil.example",
                                                       "Access-Control-Request-Method": "POST"})
    assert foreign.headers.get("access-control-allow-origin") in {None, "*"}


def test_invalid_frame_shape(client: httpx.Client) -> None:
    """A field with a wrong shape is rejected and named by frame and field.

    Args:
        client: The HTTP client.
    """
    request = load_request()
    request["gfs"]["frames"][3]["rh"] = request["gfs"]["frames"][3]["rh"][:16]
    response = client.post("/v1/forecasts", json=request)
    assert response.status_code == 422
    assert response.json()["detail"]["errors"][0].startswith("body.gfs.frames.3.rh: ")


def test_rejects_nan(client: httpx.Client) -> None:
    """A NaN value is rejected.

    Args:
        client: The HTTP client.
    """
    request = load_request()
    request["gfs"]["frames"][5]["t"][2][4] = math.nan
    content = json.dumps(request, allow_nan=True)
    response = client.post("/v1/forecasts", content=content, headers={"content-type": "application/json"})
    assert response.status_code == 422
    assert any(error.startswith("body.gfs.frames.5.t.2.4: ") for error in response.json()["detail"]["errors"])


def test_rejects_wrong_target_hour(client: httpx.Client) -> None:
    """A target that is not a three-hourly model hour is rejected.

    Args:
        client: The HTTP client.
    """
    request = {**load_request(), "target_times": ["2024-07-10T04:00:00Z"]}
    response = client.post("/v1/forecasts", json=request)
    assert response.status_code == 422 and "is not predicted" in response.json()["detail"]["errors"][0]


def test_rejects_too_many_frames(client: httpx.Client, model: dict[str, Any]) -> None:
    """A window longer than ``max_frames`` is rejected.

    Args:
        client: The HTTP client.
        model: Body of ``GET /v1/model``.
    """
    request = load_request()
    frames = request["gfs"]["frames"]
    request["gfs"]["frames"] = (frames * 3)[:model["input"]["max_frames"] + 1]
    response = client.post("/v1/forecasts", json=request)
    assert response.status_code == 422
    assert any(error.startswith("body.gfs.frames: ") for error in response.json()["detail"]["errors"])


def test_unknown_and_invalid_ids(client: httpx.Client) -> None:
    """Unknown forecast ids give 404 on every endpoint and malformed ids 422.

    Args:
        client: The HTTP client.
    """
    missing = f"/v1/forecasts/{uuid4()}"
    for url, params in [(missing, None), (f"{missing}/maps/rh.png", None), (f"{missing}/alerts", None),
                        (f"{missing}/point", {"lat": -9.5, "lon": -77.5}), (f"{missing}/frost", None),
                        (f"{missing}/frost.png", None)]:
        response = client.get(url, params=params)
        assert response.status_code == 404 and "cache-control" not in response.headers
    assert client.delete(missing).status_code == 404
    assert client.get("/v1/forecasts/not-a-uuid").status_code == 422


def test_invalid_activity(client: httpx.Client, forecast: LiveForecast, model: dict[str, Any]) -> None:
    """An activity outside the catalogue is rejected.

    Args:
        client: The HTTP client.
        forecast: The created forecast.
        model: Body of ``GET /v1/model``.
    """
    response = client.get(f"{forecast.path}/recommendations",
                          params={"activity": "surfing", **site(model, *SITE_CELLS[0])})
    assert response.status_code == 422
    assert response.json()["detail"]["errors"][0].startswith("query.activity: ")


def test_delete_forecast(client: httpx.Client, forecast: LiveForecast) -> None:
    """Deleting the forecast answers 204 and every endpoint of it then answers 404.

    Args:
        client: The HTTP client.
        forecast: The created forecast.
    """
    response = client.delete(forecast.path)
    assert response.status_code == 204 and response.content == b""
    forecast.deleted = True
    assert client.get(forecast.path).status_code == 404
    assert client.get(path_and_query(forecast.body["links"]["maps"][0]["rh"])).status_code == 404
    assert client.get(path_and_query(forecast.body["links"]["alerts"])).status_code == 404
    assert client.get(f"{forecast.path}/frost").status_code == 404
    assert client.delete(forecast.path).status_code == 404
