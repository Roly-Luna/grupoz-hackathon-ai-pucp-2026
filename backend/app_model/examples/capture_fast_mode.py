"""Record the fast mode against a running model API and compare it with the full mode on the same request.

The script reads ``examples/request_example.json`` (49 GFS frames around 2024-07-10) and, on the running API:

1. records ``GET /v1/model`` (it lists the U-Nets of each mode) as ``model.*``;
2. sends the request once in full mode (no ``mode`` field, the default) and once with ``"mode": "fast"``, timing each
   POST as seen by the client; the fast POST is recorded as ``forecast_create_fast.*`` and a ``GET`` of the stored
   fast forecast with two cells as ``forecast_get_fast_cells.*``;
3. compares the two forecasts hour by hour (maximum and RMS of |fast - full| per variable, from the 3-decimal values
   of the responses) and writes the result to ``fast_vs_full.json``;
4. deletes both forecasts, also when a step fails.

Usage (from app_modelo/, with the container up; keep the log next to the outputs):
    API_URL=http://localhost:8000 python examples/capture_fast_mode.py | tee examples/responses/fast_vs_full.log
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from capture_responses import CELLS, DEFAULT_API_URL, DEFAULT_KEEP, OUTPUT_DIR, REQUEST_FILE, TIMEOUT_S, Call, Recorder

VARIABLES = ("rh", "t", "u", "v")
SUMMARY_FILE = "fast_vs_full.json"
DECIMALS = 4


def parse_args() -> argparse.Namespace:
    """Read the command line.

    Returns:
        The parsed arguments (api_url, out, keep).
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--api-url", default=os.environ.get("API_URL", DEFAULT_API_URL),
                        help=f"Base URL of the API (default: $API_URL or {DEFAULT_API_URL})")
    parser.add_argument("--out", type=Path, default=OUTPUT_DIR, help="Output directory (default: examples/responses)")
    parser.add_argument("--keep", type=int, default=DEFAULT_KEEP,
                        help=f"Elements kept per array in the trimmed files (default: {DEFAULT_KEEP})")
    return parser.parse_args()


def maps_of(body: dict[str, Any]) -> np.ndarray:
    """Stack the full-grid maps of a forecast body.

    Args:
        body: A ``ForecastResponse`` body returned without ``cells``.

    Returns:
        Shape (hours, 4, 70, 35), float64, channels rh, t, u, v.
    """
    return np.array([[frame["grid"][name] for name in VARIABLES] for frame in body["forecasts"]], dtype=np.float64)


def compare(full: dict[str, Any], fast: dict[str, Any]) -> dict[str, Any]:
    """Differences between a fast and a full forecast of the same request.

    Args:
        full: Body of the full-mode POST.
        fast: Body of the fast-mode POST.

    Returns:
        Per valid time and over the 03-21 UTC hours: maximum and RMS of |fast - full| for each variable.

    Raises:
        ValueError: If the two forecasts do not have the same valid times.
    """
    times = [frame["valid_time"] for frame in full["forecasts"]]
    if times != [frame["valid_time"] for frame in fast["forecasts"]]:
        raise ValueError("The two forecasts have different valid times")
    diff = np.abs(maps_of(fast) - maps_of(full))

    def stats(block: np.ndarray) -> dict[str, dict[str, float]]:
        """Maximum and RMS of a block of absolute differences, per variable.

        Args:
            block: Shape (hours, 4, 70, 35).

        Returns:
            ``{"max": {var: value}, "rms": {var: value}}``.
        """
        return {"max": {name: round(float(block[:, k].max()), DECIMALS) for k, name in enumerate(VARIABLES)},
                "rms": {name: round(float(np.sqrt((block[:, k] ** 2).mean())), DECIMALS)
                        for k, name in enumerate(VARIABLES)}}

    blend_hours = np.array([not time.endswith("T00:00:00Z") for time in times])
    return {"per_valid_time": {time: stats(diff[i:i + 1]) for i, time in enumerate(times)},
            "hours_03_21_utc": stats(diff[blend_hours]), "hours_00_utc": stats(diff[~blend_hours])}


def timed_post(recorder: Recorder, call: Call) -> tuple[dict[str, Any], float]:
    """Send a POST through the recorder and time it as seen by the client.

    Args:
        recorder: The recorder.
        call: The POST call.

    Returns:
        The response body and the wall time in seconds.
    """
    started = time.perf_counter()
    body = recorder.record(call, 201).json()
    return body, time.perf_counter() - started


def main() -> None:
    """Record the model card and a fast forecast, compare fast with full, then delete both forecasts."""
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    request = json.loads(REQUEST_FILE.read_text())
    created: list[str] = []
    with httpx.Client(base_url=args.api_url.rstrip("/"), timeout=TIMEOUT_S) as http:
        recorder = Recorder(http, args.out, args.keep)
        recorder.record(Call("model", "GET", "/v1/model"), 200)
        try:
            started = time.perf_counter()
            full_response = http.post("/v1/forecasts", json=request)
            full_seconds = time.perf_counter() - started
            full_response.raise_for_status()
            full = full_response.json()
            created.append(full["forecast_id"])
            print(f"{full_response.status_code} POST full -> {full['forecast_id']}")
            fast_body = {**request, "mode": "fast"}
            fast, fast_seconds = timed_post(recorder, Call("forecast_create_fast", "POST", "/v1/forecasts",
                                                           body=fast_body, body_file=REQUEST_FILE.name))
            created.append(fast["forecast_id"])
            recorder.record(Call("forecast_get_fast_cells", "GET", f"/v1/forecasts/{fast['forecast_id']}",
                                 {"cells": CELLS}), 200)
            summary = {
                "request": f"examples/{REQUEST_FILE.name}",
                "api_url": args.api_url,
                "full": {"forecast_id": full["forecast_id"], "mode_field": full.get("mode"),
                         "latency_ms": full["latency_ms"], "client_seconds": round(full_seconds, 3)},
                "fast": {"forecast_id": fast["forecast_id"], "mode_field": fast.get("mode"),
                         "latency_ms": fast["latency_ms"], "client_seconds": round(fast_seconds, 3)},
                "latency_ratio_fast_over_full": round(fast["latency_ms"] / full["latency_ms"], 3),
                "abs_diff_fast_minus_full": compare(full, fast),
            }
        finally:
            for forecast_id in created:
                status = http.delete(f"/v1/forecasts/{forecast_id}").status_code
                print(f"{status} DELETE {forecast_id}")
    (args.out / SUMMARY_FILE).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in summary.items() if key != "abs_diff_fast_minus_full"}, indent=2))
    print(json.dumps({key: summary["abs_diff_fast_minus_full"][key] for key in ("hours_03_21_utc", "hours_00_utc")},
                     indent=2))


if __name__ == "__main__":
    main()
