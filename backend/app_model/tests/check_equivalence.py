"""Equivalence check of the real-time API model against the v10b Kaggle submission (runs on Modal, needs the bundle).

    MODAL_MODULE=modal_app.app_check scripts/modal_analysis.sh --script app_modelo/tests/check_equivalence.py \
        --tag <tag> --big

For every test day D the GFS window a client would send (the frames of ``data/test.npz`` from D-1 12 UTC to D+1 12 UTC)
is turned into a ``GfsSeries`` and the 8 target hours of D are predicted by ``V10bForecaster`` loaded from
``$API_BUNDLE_DIR``. The maps are compared with ``final_blend_v10b_mix8_day_w13_fields.npz`` (keys blend, unet,
ridge = linear share): the final maps at every hour, the U-Net mean and the linear share at 03-21 UTC. Then one full
HTTP round trip runs through FastAPI's TestClient with an in-memory repository (POST, GET, PNG maps, point, alerts);
the bodies of the GET requests are saved in ``$OUT_DIR/responses/`` as real response examples. Exits with code 1 when a difference exceeds its tolerance.

Known exception: the 00 UTC map averages the previous 12 hours of RH. When those hours are missing (2 July: 1 July is
not in the data; 1 August: 31 July is not in the data) the submission fell back to the 12 frames before them in its
timeline (30 June, 30 July), which a client window does not contain. Those two 00 UTC frames are reported apart, and
for 1 August the frame is predicted again with the frames the submission used, which must match.
"""

from __future__ import annotations

import json
import os
import resource
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from uuid import UUID

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from service.core.blend import V10bForecaster
from service.core.timeline import GfsSeries
from service.main import create_app
from service.repository import ForecastRecord

VARIABLES = ("RH", "T", "U", "V")
DEN = np.array([25.360, 2.0652, 2.6776, 2.0876])
REFERENCE = Path(os.environ.get("JADNET_ANALYSIS", "artifacts/modal_volume/analysis"),
                 "api_reference", "final_blend_v10b_mix8_day_w13_fields.npz")
TEST_GFS = Path(os.environ.get("JADNET_DATA", "data"), "test.npz")
BUNDLE = Path(os.environ.get("API_BUNDLE_DIR", "app_modelo/artifacts"))
REQUEST_EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "request_example.json"
OUT_DIR = Path(os.environ["OUT_DIR"]) if "OUT_DIR" in os.environ else None
# Largest accepted |difference| per variable (RH %, T K, U m/s, V m/s). The U-Nets run in float32 on CPU while the
# submission used float16 GPU outputs (about 0.01 % RH); the linear models are exact up to float32 rounding.
TOLERANCE = {"blend": np.array([0.05, 0.01, 0.01, 0.01]), "unet": np.array([0.05, 0.01, 0.01, 0.01]),
             "linear": np.array([1e-2, 1e-3, 1e-3, 1e-3])}
LAG_HOURS = 12


@dataclass(frozen=True)
class DayResult:
    """Predictions of one test day.

    Attributes:
        times: The 8 target times.
        blend: Final maps, shape (8, 4, 70, 35).
        unet: U-Net mean at 03-21 UTC, shape (7, 4, 70, 35).
        linear: Linear share at 03-21 UTC, shape (7, 4, 70, 35).
        seconds: Model time for the 8 targets.
        frames: Number of GFS frames in the window.
    """

    times: pd.DatetimeIndex
    blend: np.ndarray
    unet: np.ndarray
    linear: np.ndarray
    seconds: float
    frames: int


class MemoryRepository:
    """In-memory ``ForecastRepository`` for the HTTP round trip."""

    def __init__(self) -> None:
        """Create an empty store."""
        self.records: dict[UUID, ForecastRecord] = {}

    def ping(self) -> bool:
        """Report availability.

        Returns:
            Always True.
        """
        return True

    def save(self, record: ForecastRecord) -> None:
        """Store a forecast.

        Args:
            record: The forecast.
        """
        self.records[record.id] = record

    def get(self, forecast_id: UUID) -> ForecastRecord | None:
        """Load a forecast.

        Args:
            forecast_id: Its identifier.

        Returns:
            The forecast, or None.
        """
        return self.records.get(forecast_id)


def load_test_gfs(path: Path) -> tuple[pd.DatetimeIndex, np.ndarray]:
    """Read the test GFS cube.

    Args:
        path: ``test.npz`` with ``X`` (n, 17, 13, 4) and ``times`` (YYYYMMDDHH).

    Returns:
        Valid times and the float32 cube.
    """
    with np.load(path) as data:
        return pd.to_datetime(data["times"].astype(str), format="%Y%m%d%H"), data["X"].astype(np.float32)


def client_window(times: pd.DatetimeIndex, cube: np.ndarray, day: pd.Timestamp) -> GfsSeries:
    """The GFS series a client sends for a day: D-1 12 UTC to D+1 12 UTC, clipped to the available frames.

    Args:
        times: Valid times of the test cube.
        cube: The test cube.
        day: The day (midnight UTC).

    Returns:
        The series of the window.
    """
    rows = (times >= day - pd.Timedelta(hours=12)) & (times <= day + pd.Timedelta(hours=36))
    return GfsSeries(times=times[rows], cube=cube[rows])


def predict_day(forecaster: V10bForecaster, series: GfsSeries, day: pd.Timestamp) -> DayResult:
    """Predict the 8 target hours of a day and keep the U-Net and linear shares.

    Args:
        forecaster: The loaded model.
        series: The client window of the day.
        day: The day (midnight UTC).

    Returns:
        The predictions and the model time.
    """
    targets = pd.date_range(day, periods=8, freq="3h")
    rows = np.array([series.row_of(t) for t in targets])
    started = time.perf_counter()
    initial = forecaster.predict(series, [targets[0]])
    parts = forecaster.predict_parts(series, rows[1:])
    seconds = time.perf_counter() - started
    return DayResult(times=targets, blend=np.concatenate([initial, parts.blend]), unet=parts.unet,
                     linear=parts.linear, seconds=seconds, frames=len(series))


def max_mean(diff: np.ndarray) -> str:
    """Format the max and mean |difference| per variable.

    Args:
        diff: Differences, shape (n, 4, 70, 35).

    Returns:
        Text such as ``RH 1.2e-02/3.0e-04 T ...`` (max / mean).
    """
    absolute = np.abs(diff)
    return " ".join(f"{name} {absolute[:, k].max():.1e}/{absolute[:, k].mean():.1e}" for k, name in enumerate(VARIABLES))


def skill_units(diff: np.ndarray) -> np.ndarray:
    """RMS of a difference divided by the score denominators (an upper bound of the score change per variable).

    Args:
        diff: Differences, shape (n, 4, 70, 35).

    Returns:
        RMS(diff) / DEN per variable, shape (4,).
    """
    return np.sqrt((diff.astype(np.float64) ** 2).mean(axis=(0, 2, 3))) / DEN


def report(name: str, diff: np.ndarray) -> bool:
    """Print the overall comparison of one quantity and check its tolerance.

    Args:
        name: ``blend``, ``unet`` or ``linear``.
        diff: Differences, shape (n, 4, 70, 35).

    Returns:
        True when every variable is within tolerance.
    """
    worst = np.abs(diff).max(axis=(0, 2, 3))
    units = skill_units(diff)
    ok = bool((worst <= TOLERANCE[name]).all())
    print(f"{name:7s} frames {len(diff):3d} | max |diff| {np.round(worst, 6).tolist()} | RMS/DEN "
          f"{[f'{u:.2e}' for u in units]} mean {units.mean():.2e} | {'PASS' if ok else 'FAIL'}")
    return ok


def lag_window_missing(times: pd.DatetimeIndex, day: pd.Timestamp) -> bool:
    """Whether some of the 12 hours before 00 UTC of a day are missing from the test cube.

    Args:
        times: Valid times of the test cube.
        day: The day (midnight UTC).

    Returns:
        True when the 00 UTC map of the day cannot see its whole lag window.
    """
    return not all(day - pd.Timedelta(hours=k) in times for k in range(1, LAG_HOURS + 1))


def submission_window(times: pd.DatetimeIndex, cube: np.ndarray, day: pd.Timestamp) -> GfsSeries | None:
    """The client window of a day plus the 12 earlier test frames the submission fell back to (with a time gap).

    Args:
        times: Valid times of the test cube.
        cube: The test cube.
        day: The day (midnight UTC).

    Returns:
        The gapped series, or None when the cube has no frame before the day (the fallback frames were training ones).
    """
    first = int(times.get_loc(day))
    if first == 0:
        return None
    window = client_window(times, cube, day)
    earlier = slice(max(first - LAG_HOURS, 0), first)
    return GfsSeries(times=times[earlier].append(window.times), cube=np.concatenate([cube[earlier], window.cube]))


def check_lag_exception(forecaster: V10bForecaster, times: pd.DatetimeIndex, cube: np.ndarray, day: pd.Timestamp,
                        reference: np.ndarray, client_diff: np.ndarray) -> bool:
    """Report a 00 UTC frame whose lag window is missing and, when possible, reproduce the submission's fallback.

    Args:
        forecaster: The loaded model.
        times: Valid times of the test cube.
        cube: The test cube.
        day: The day (midnight UTC).
        reference: Submission blend of the day's 00 UTC frame, shape (4, 70, 35).
        client_diff: Difference of the client-window prediction, shape (1, 4, 70, 35).

    Returns:
        True when the fallback reproduction matches the submission (or cannot be built from test frames).
    """
    print(f"{day:%Y-%m-%d} 00 UTC: lag window missing in the data, client window vs submission {max_mean(client_diff)}")
    series = submission_window(times, cube, day)
    if series is None:
        print("    the submission fell back to training frames (not in test.npz): not reproducible here")
        return True
    diff = forecaster.predict(series, [day]) - reference[None]
    ok = bool((np.abs(diff).max(axis=(0, 2, 3)) <= TOLERANCE["blend"]).all())
    print(f"    with the 12 earlier test frames the submission used ({series.times[0]:%m-%d %H} to "
          f"{series.times[LAG_HOURS - 1]:%m-%d %H} UTC): {max_mean(diff)} | {'PASS' if ok else 'FAIL'}")
    return ok


def compare_submission(forecaster: V10bForecaster) -> bool:
    """Predict every test day as a client would and compare with the submission fields.

    Args:
        forecaster: The loaded model.

    Returns:
        True when every comparison passes.
    """
    times, cube = load_test_gfs(TEST_GFS)
    reference = np.load(REFERENCE)
    index = {t: i for i, t in enumerate(pd.to_datetime(reference["times"].astype(str), format="%Y%m%d%H"))}
    blend, unet, linear, seconds, passed = [], [], [], [], True
    for day in pd.DatetimeIndex(times.normalize().unique()):
        result = predict_day(forecaster, client_window(times, cube, day), day)
        at = [index[t] for t in result.times]
        diffs = (result.blend - reference["blend"][at], result.unet - reference["unet"][at[1:]],
                 result.linear - reference["ridge"][at[1:]])
        if lag_window_missing(times, day):
            passed = check_lag_exception(forecaster, times, cube, day, reference["blend"][at[0]], diffs[0][:1]) and passed
            diffs = (diffs[0][1:], diffs[1], diffs[2])
        blend.append(diffs[0])
        unet.append(diffs[1])
        linear.append(diffs[2])
        seconds.append(result.seconds)
        print(f"{day:%Y-%m-%d} frames {result.frames:2d} {result.seconds:5.1f} s | blend {max_mean(diffs[0])} | "
              f"unet {max_mean(diffs[1])} | lin {max_mean(diffs[2])}", flush=True)
    print(f"\nModel time per day (8 targets): median {np.median(seconds):.1f} s, max {np.max(seconds):.1f} s; "
          f"per target hour {np.median(seconds) / 8:.2f} s (max |diff| / mean |diff| above; RMS/DEN below)")
    results = [report("blend", np.concatenate(blend)), report("unet", np.concatenate(unet)),
               report("linear", np.concatenate(linear))]
    return all(results) and passed


def timed(client: TestClient, method: str, url: str, **kwargs: object) -> tuple[object, float]:
    """Send one request and measure its wall time.

    Args:
        client: The test client.
        method: HTTP method.
        url: Path and query.
        **kwargs: Extra arguments of ``TestClient.request`` (e.g. ``json``).

    Returns:
        The response and the elapsed seconds.

    Raises:
        RuntimeError: If the response status is not 2xx.
    """
    started = time.perf_counter()
    response = client.request(method, url, **kwargs)
    elapsed = time.perf_counter() - started
    if not response.is_success:
        raise RuntimeError(f"{method} {url} -> {response.status_code}: {response.text[:500]}")
    return response, elapsed


def save_response(name: str, content: bytes) -> None:
    """Keep a response body as an example under ``$OUT_DIR/responses/`` (skipped when OUT_DIR is not set).

    Args:
        name: File name.
        content: Raw response body.
    """
    if OUT_DIR is None:
        return
    folder = OUT_DIR / "responses"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_bytes(content)


def http_round_trip(forecaster: V10bForecaster) -> bool:
    """POST the example request, read it back in every format and compare the maps with the submission.

    Args:
        forecaster: The loaded model.

    Returns:
        True when the returned maps match the submission within the blend tolerance (plus 3-decimal rounding).
    """
    client = TestClient(create_app(forecaster=forecaster, repository=MemoryRepository()))
    payload = json.loads(REQUEST_EXAMPLE.read_text())
    created, seconds = timed(client, "POST", "/v1/forecasts", json=payload)
    body = created.json()
    forecast_id = body["forecast_id"]
    print(f"\nPOST /v1/forecasts: {created.status_code}, {seconds:.1f} s wall, model latency_ms "
          f"{body['latency_ms']}, {len(body['forecasts'])} targets, warnings {body['warnings']}, "
          f"response {len(created.content) / 1e6:.2f} MB")
    requests = {
        "forecast_full.json": f"/v1/forecasts/{forecast_id}",
        "forecast_cells.json": f"/v1/forecasts/{forecast_id}?cells=35:17,10:5",
        "map_rh.png": f"/v1/forecasts/{forecast_id}/maps/rh.png?valid_time={body['forecasts'][4]['valid_time']}",
        "map_t.png": f"/v1/forecasts/{forecast_id}/maps/t.png?valid_time={body['forecasts'][2]['valid_time']}",
        "map_wind.png": f"/v1/forecasts/{forecast_id}/maps/wind.png?valid_time={body['forecasts'][6]['valid_time']}",
        "point.json": f"/v1/forecasts/{forecast_id}/point?lat=-9.53&lon=-77.53",
        "alerts.json": f"/v1/forecasts/{forecast_id}/alerts?frost_c=0&wind_ms=12&dry_rh=20",
        "model.json": "/v1/model",
        "health.json": "/health",
    }
    for name, url in requests.items():
        response, elapsed = timed(client, "GET", url)
        print(f"GET {url}: {response.status_code} {response.headers['content-type']} "
              f"{len(response.content) / 1e3:.0f} kB {elapsed * 1000:.0f} ms")
        save_response(name, response.content)
    reference = np.load(REFERENCE)
    index = {t: i for i, t in enumerate(pd.to_datetime(reference["times"].astype(str), format="%Y%m%d%H"))}
    names = ("rh", "t", "u", "v")
    returned = np.array([[frame["grid"][name] for name in names] for frame in body["forecasts"]], dtype=np.float32)
    at = [index[pd.Timestamp(frame["valid_time"]).tz_convert(None)] for frame in body["forecasts"]]
    diff = returned - reference["blend"][at]
    worst = np.abs(diff).max(axis=(0, 2, 3))
    ok = bool((worst <= TOLERANCE["blend"] + 5e-4).all())
    print(f"HTTP maps vs submission: max |diff| {np.round(worst, 6).tolist()} | {'PASS' if ok else 'FAIL'}")
    return ok


def main() -> None:
    """Load the bundle, run both checks and exit with code 1 on failure."""
    started = time.perf_counter()
    forecaster = V10bForecaster.load(BUNDLE)
    print(f"Loaded {BUNDLE} in {time.perf_counter() - started:.1f} s; "
          f"peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.2f} GB")
    passed = compare_submission(forecaster)
    passed = http_round_trip(forecaster) and passed
    print(f"Peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.2f} GB")
    print("CHECK PASSED" if passed else "CHECK FAILED")
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
