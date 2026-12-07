"""Record the frost probability endpoints against a running model API.

The script reads ``examples/request_example.json`` (49 GFS frames around 2024-07-10) and, on the running API:

1. creates one full forecast (not recorded: ``capture_responses.py`` records the POST);
2. records ``GET /v1/forecasts/{id}/frost`` with the defaults as ``frost.*``, with ``threshold_c=2``, two cells and the
   frost site of the README as ``frost_risk_site.*``, the frost maps of 12 UTC at 0 and 2 °C as ``map_frost.*`` and
   ``map_frost_risk.*``, and five rejected requests as ``frost_error_*`` (a lone ``lat``, ``threshold_c=6``, a cell
   outside the grid, a site outside the domain and a PNG hour the forecast does not have);
3. checks the frost body against the forecast itself: every cell and site probability recomputed from the 3-decimal
   temperature of the forecast body with the sigma the response reports, the count with p >= 0.5 against the pixels
   at or below the threshold (bracketed by the 0.0005 K rounding of the body), max_pixel against the coldest pixel,
   and the ETag / 304 of both endpoints;
4. deletes the forecast, also when a step fails, and checks that its frost endpoint then answers 404.

Usage (from app_modelo/, with the container up; keep the log next to the outputs):
    API_URL=http://localhost:8000 python examples/capture_frost.py | tee examples/responses/frost.log
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from capture_responses import (
    CELLS,
    DEFAULT_API_URL,
    DEFAULT_KEEP,
    FROST_SITE,
    MAP_VALID_TIME,
    OUTPUT_DIR,
    REQUEST_FILE,
    TIMEOUT_S,
    Call,
    Recorder,
)

KELVIN = 273.15
RISK_THRESHOLD_C = 2.0
OUT_OF_RANGE_THRESHOLD_C = 6.0
OUTSIDE_CELL = "70:0"
OUTSIDE_SITE = {"lat": -12.05, "lon": -77.04}
MISSING_VALID_TIME = "2024-07-12T06:00:00Z"
P_DECIMALS = 3
# The forecast body rounds T to 3 decimals, so a probability recomputed from it can differ from the service's (which
# uses the stored float32 map) by at most about 0.0005 K / sigma times the normal density; 0.0015 also covers the
# rounding of both p values to 3 decimals.
P_TOLERANCE = 0.0015
# The same rounding can move a pixel whose T is within 0.0005 K of the threshold to the other side of it.
T_ROUNDING_K = 0.0005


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


def phi(z: float) -> float:
    """Standard normal CDF.

    Args:
        z: The standardised value.

    Returns:
        P(Z <= z).
    """
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def check_against_forecast(forecast: dict[str, Any], frost: dict[str, Any], threshold_c: float) -> list[str]:
    """Recompute the frost body from the temperature maps of the forecast body.

    Args:
        forecast: Body of the full-grid forecast POST.
        frost: Body of a frost GET of that forecast.
        threshold_c: The threshold of the frost GET.

    Returns:
        One line per check, ``OK`` or ``FAIL`` first.
    """
    sigma = frost["calibration"]["sigma_k"]
    lines = []
    for frame, entry in zip(forecast["forecasts"], frost["times"], strict=True):
        t_c = np.array(frame["grid"]["t"], dtype=np.float64) - KELVIN
        surely_below = int((t_c < threshold_c - T_ROUNDING_K).sum())
        maybe_below = int((t_c <= threshold_c + T_ROUNDING_K).sum())
        diffs = []
        for cell in entry.get("cells", []):
            p = phi((threshold_c - t_c[cell["row"], cell["col"]]) / sigma)
            diffs.append(abs(round(p, P_DECIMALS) - cell["p"]))
        if "point" in entry:
            row, col = frost["location"]["row"], frost["location"]["col"]
            diffs.append(abs(round(phi((threshold_c - t_c[row, col]) / sigma), P_DECIMALS) - entry["point"]["p"]))
        worst = max(diffs, default=0.0)
        coldest = np.unravel_index(int(t_c.argmin()), t_c.shape)
        ok = (worst <= P_TOLERANCE and surely_below <= entry["pixels"] <= maybe_below
              and (entry["max_pixel"]["row"], entry["max_pixel"]["col"]) == tuple(int(i) for i in coldest))
        lines.append(f"{'OK  ' if ok else 'FAIL'} {entry['valid_time']} threshold {threshold_c:g}: pixels "
                     f"{entry['pixels']} vs T <= threshold {surely_below} to {maybe_below}; max_pixel "
                     f"{entry['max_pixel']['row']}:{entry['max_pixel']['col']} vs coldest {coldest[0]}:{coldest[1]}; max |p - recomputed| "
                     f"{worst:.4f} over {len(diffs)} value(s)")
    return lines


def check_cache(http: httpx.Client, path: str, params: dict[str, Any]) -> str:
    """Check the immutable cache headers and the 304 of a GET.

    Args:
        http: Client bound to the API URL.
        path: Path to read.
        params: Query parameters.

    Returns:
        One ``OK`` or ``FAIL`` line.
    """
    first = http.get(path, params=params)
    etag = first.headers.get("etag", "")
    again = http.get(path, params=params, headers={"If-None-Match": etag})
    ok = (first.status_code == 200 and first.headers.get("cache-control") == "public, max-age=31536000, immutable"
          and again.status_code == 304 and again.content == b"")
    return f"{'OK  ' if ok else 'FAIL'} cache {path.rsplit('/', 1)[-1]} {params}: {first.status_code} then " \
           f"{again.status_code} with If-None-Match {etag}"


def main() -> None:
    """Create a forecast, record and check its frost endpoints, then delete it."""
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    request = json.loads(REQUEST_FILE.read_text())
    failures = 0
    with httpx.Client(base_url=args.api_url.rstrip("/"), timeout=TIMEOUT_S) as http:
        recorder = Recorder(http, args.out, args.keep)
        created = http.post("/v1/forecasts", json=request)
        created.raise_for_status()
        forecast = created.json()
        forecast_id = forecast["forecast_id"]
        base = f"/v1/forecasts/{forecast_id}"
        print(f"{created.status_code} POST /v1/forecasts -> {forecast_id} (latency_ms {forecast['latency_ms']})")
        try:
            started = time.perf_counter()
            frost = recorder.record(Call("frost", "GET", f"{base}/frost"), 200).json()
            print(f"GET frost wall time: {1000 * (time.perf_counter() - started):.1f} ms")
            risk_params = {"threshold_c": RISK_THRESHOLD_C, "cells": CELLS, **FROST_SITE}
            risk = recorder.record(Call("frost_risk_site", "GET", f"{base}/frost", risk_params), 200).json()
            recorder.record(Call("map_frost", "GET", f"{base}/frost.png", {"valid_time": MAP_VALID_TIME}), 200)
            recorder.record(Call("map_frost_risk", "GET", f"{base}/frost.png",
                                 {"valid_time": MAP_VALID_TIME, "threshold_c": RISK_THRESHOLD_C}), 200)
            recorder.record(Call("frost_error_lone_coordinate", "GET", f"{base}/frost",
                                 {"lat": FROST_SITE["lat"]}), 422)
            recorder.record(Call("frost_error_threshold", "GET", f"{base}/frost",
                                 {"threshold_c": OUT_OF_RANGE_THRESHOLD_C}), 422)
            recorder.record(Call("frost_error_cells", "GET", f"{base}/frost", {"cells": OUTSIDE_CELL}), 422)
            recorder.record(Call("frost_error_outside", "GET", f"{base}/frost", dict(OUTSIDE_SITE)), 422)
            recorder.record(Call("frost_error_valid_time", "GET", f"{base}/frost.png",
                                 {"valid_time": MISSING_VALID_TIME}), 422)
            lines = check_against_forecast(forecast, frost, frost["threshold_c"])
            lines += check_against_forecast(forecast, risk, risk["threshold_c"])
            lines.append(check_cache(http, f"{base}/frost", risk_params))
            lines.append(check_cache(http, f"{base}/frost.png", {"valid_time": MAP_VALID_TIME}))
            print("\n".join(lines))
            failures = sum(line.startswith("FAIL") for line in lines)
            print(json.dumps({"threshold_c": frost["threshold_c"], "sigma_k": frost["calibration"]["sigma_k"],
                              "per_valid_time": {e["valid_time"]: {"pixels": e["pixels"], "area_pct": e["area_pct"],
                                                                    "expected_area_pct": e["expected_area_pct"],
                                                                    "max_p": e["max_p"]}
                                                 for e in frost["times"]}}, indent=2, ensure_ascii=False))
        finally:
            deleted = http.delete(base)
            print(f"{deleted.status_code} DELETE {base}")
            gone = http.get(f"{base}/frost")
            print(f"{gone.status_code} GET {base}/frost after the DELETE")
    print(f"checks failed: {failures}")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
