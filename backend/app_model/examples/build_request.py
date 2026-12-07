"""Simulated client: build a ``POST /v1/forecasts`` body from a GFS cube file.

The service never reads files; a real client would fetch the GFS fields itself. This script takes them from any
``.npz`` with ``X`` (n, 17, 13, 4: RH %, T K, U m/s, V m/s; row 0 north) and ``times`` (``YYYYMMDDHH`` UTC), such as
``data/test.npz``, and writes the request for the recommended window of one day: 12 UTC of the previous day to
12 UTC of the next day (clipped to the hours present in the file).

Usage (from app_modelo/):
    python examples/build_request.py --gfs ../data/test.npz --day 2024-07-10 --out examples/request_example.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

VARIABLES = ("rh", "t", "u", "v")
HOURS_BEFORE_DAY = 12
HOURS_AFTER_DAY = 36


def parse_args() -> argparse.Namespace:
    """Read the command line.

    Returns:
        The parsed arguments (gfs, day, out).
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gfs", type=Path, required=True, help="npz file with X and times")
    parser.add_argument("--day", type=pd.Timestamp, required=True, help="UTC day to forecast, YYYY-MM-DD")
    parser.add_argument("--out", type=Path, default=None, help="Output JSON file (default: stdout)")
    return parser.parse_args()


def load_cube(path: Path) -> tuple[pd.DatetimeIndex, np.ndarray]:
    """Read a GFS cube file.

    Args:
        path: npz file with ``X`` and ``times``.

    Returns:
        The valid times (naive UTC) and the cube (n, 17, 13, 4) float32.
    """
    with np.load(path) as data:
        return pd.to_datetime(data["times"], format="%Y%m%d%H"), data["X"].astype(np.float32)


def window_rows(times: pd.DatetimeIndex, day: pd.Timestamp) -> np.ndarray:
    """Rows of the recommended window of a day, clipped to the file.

    Args:
        times: Valid times of the file.
        day: The day to forecast (midnight UTC).

    Returns:
        Row indices of consecutive hours from 12 UTC of the previous day to 12 UTC of the next day.

    Raises:
        ValueError: If the day is not in the file or the hours of the window are not consecutive.
    """
    start = day - pd.Timedelta(hours=HOURS_BEFORE_DAY)
    end = day + pd.Timedelta(hours=HOURS_AFTER_DAY)
    rows = np.flatnonzero((times >= start) & (times <= end))
    if not (times[rows] == day).any():
        raise ValueError(f"{day:%Y-%m-%d} 00 UTC is not in the file")
    if (np.diff(times[rows]) != pd.Timedelta(hours=1)).any():
        raise ValueError("The hours of the window are not consecutive")
    return rows


def exact_values(field: np.ndarray) -> list[list[float]]:
    """Convert a float32 field to JSON numbers that read back to the very same float32 values.

    Args:
        field: A float32 array.

    Returns:
        Nested lists of the shortest decimal representations.
    """
    return field.astype(str).astype(np.float64).tolist()


def build_request(times: pd.DatetimeIndex, cube: np.ndarray, rows: np.ndarray, reference: str) -> dict[str, object]:
    """Build the request body.

    Args:
        times: Valid times of the file.
        cube: GFS cube (n, 17, 13, 4).
        rows: Rows of the window.
        reference: Value of ``client_reference``.

    Returns:
        The JSON-ready request body (default targets: the service picks the hours with full context).
    """
    frames = [{name: exact_values(cube[row, :, :, k]) for k, name in enumerate(VARIABLES)} for row in rows]
    return {
        "gfs": {"start_time": times[rows[0]].strftime("%Y-%m-%dT%H:%M:%SZ"), "frames": frames},
        "client_reference": reference,
    }


def main() -> None:
    """Write the request JSON for the chosen day."""
    args = parse_args()
    times, cube = load_cube(args.gfs)
    day = args.day.normalize()
    rows = window_rows(times, day)
    body = build_request(times, cube, rows, f"example-{day:%Y-%m-%d}")
    text = json.dumps(body, separators=(",", ":"))
    if args.out is None:
        print(text)
        return
    args.out.write_text(text)
    print(f"{args.out}: {len(rows)} frames from {times[rows[0]]} to {times[rows[-1]]} UTC, {len(text) / 1e3:.0f} kB")


if __name__ == "__main__":
    main()
