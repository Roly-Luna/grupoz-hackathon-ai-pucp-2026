"""Export the static data assets of the frontend (public/data/) from the repository's own files.

Reads only ``data/test.npz`` (the GFS test period), ``app_modelo/artifacts/static.npz`` (the API's copy of the grid
geometry) and ``app_modelo/README.md`` (the sites table); never ``data/train.npz``. Needs only numpy.

Writes:
    public/data/gfs_test.bin        float32 little-endian, shape (n, 17, 13, 4), C order: RH %, T K, U m/s, V m/s;
                                    GFS row 0 = north, column 0 = west (the layout of frames[i].rh[row][col]).
    public/data/gfs_test.meta.json  times, shape, variables, units, row order, valid days and their windows.
    public/data/grid.json           WRF dem/lats/lons (row 0 = south), GFS lats/lons (row 0 = north) and, for every
                                    WRF pixel, the flat index of its nearest GFS cell.
    public/data/places.json         the named sites of the README table, checked against the grid.

Then verifies the cube against ``app_modelo/examples/request_example.json`` (D = 2024-07-10).

Usage (from the repository root):
    .venv/bin/python frontend/scripts/export_assets.py
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

FRONTEND = Path(__file__).resolve().parents[1]
REPO = FRONTEND.parent
OUT = FRONTEND / "public" / "data"
TEST_NPZ = REPO / "data" / "test.npz"
STATIC_NPZ = REPO / "app_modelo" / "artifacts" / "static.npz"
README = REPO / "app_modelo" / "README.md"
REQUEST_EXAMPLE = REPO / "app_modelo" / "examples" / "request_example.json"

VARIABLES = ("rh", "t", "u", "v")
UNITS = {"rh": "%", "t": "K", "u": "m/s", "v": "m/s"}
HOURS_BEFORE_DAY = 12  # window starts at 12 UTC of D-1
HOURS_AFTER_DAY = 36  # window ends at 12 UTC of D+1
WINDOW_FRAMES = HOURS_BEFORE_DAY + HOURS_AFTER_DAY + 1  # 49
TARGET_HOURS_UTC = [0, 3, 6, 9, 12, 15, 18, 21]
# Same constants and range as app_modelo/service/core/grid.py and products.py.
LAT_RANGE = (-10.2776, -8.3897)
LON_RANGE = (-78.0466, -77.0900)
KM_PER_DEGREE_LAT = 110.57
KM_PER_DEGREE_LON_EQUATOR = 111.32


def f32_list(values: np.ndarray) -> list[float]:
    """Shortest decimal strings that read back to the same float32 values."""
    return np.asarray(values, dtype=np.float32).astype(str).astype(np.float64).tolist()


def iso(moment: datetime) -> str:
    return moment.strftime("%Y-%m-%dT%H:%M:%SZ")


def export_gfs() -> tuple[list[datetime], np.ndarray, dict[str, dict[str, object]]]:
    """Write gfs_test.bin and gfs_test.meta.json; return the times, the cube and the windows of the valid days."""
    with np.load(TEST_NPZ) as data:
        cube = np.ascontiguousarray(data["X"], dtype="<f4")
        raw_times = [str(t) for t in data["times"]]
    if cube.ndim != 4 or cube.shape[1:] != (17, 13, 4) or not np.isfinite(cube).all():
        raise ValueError(f"Unexpected GFS cube: shape {cube.shape}")
    times = [datetime.strptime(t, "%Y%m%d%H").replace(tzinfo=timezone.utc) for t in raw_times]
    index = {t: i for i, t in enumerate(times)}

    windows: dict[str, dict[str, object]] = {}
    for day in sorted({t.replace(hour=0) for t in times}):
        start = day - timedelta(hours=HOURS_BEFORE_DAY)
        rows = [index.get(start + timedelta(hours=h)) for h in range(WINDOW_FRAMES)]
        # Full window only: every hour present and stored consecutively in the cube.
        if all(r is not None for r in rows) and rows == list(range(rows[0], rows[0] + WINDOW_FRAMES)):
            windows[day.strftime("%Y-%m-%d")] = {"startIndex": rows[0], "startTime": iso(start),
                                                 "endTime": iso(times[rows[-1]]), "frames": WINDOW_FRAMES}

    (OUT / "gfs_test.bin").write_bytes(cube.tobytes(order="C"))
    meta = {
        "source": "data/test.npz (GFS test period of the hackathon)",
        "file": "gfs_test.bin",
        "dtype": "float32",
        "byteOrder": "little-endian",
        "layout": "C order (frame, row, col, variable); offset = ((frame*17 + row)*13 + col)*4 + variable",
        "shape": list(cube.shape),
        "variables": list(VARIABLES),
        "units": UNITS,
        "rowOrder": "north_to_south",
        "colOrder": "west_to_east",
        "rowOrderNote": "GFS row 0 = north (lat -7.25), row 16 = south (lat -11.25); column 0 = west (lon -79.0). "
                        "Same layout as frames[i].rh[row][col] in POST /v1/forecasts.",
        "times": [iso(t) for t in times],
        "timesNote": "Hourly valid times (UTC). The cube is not continuous: missing days are skipped, so a frame "
                     "index is not an hour offset. Use the windows map to build requests.",
        "targetHoursUtc": TARGET_HOURS_UTC,
        "validDays": list(windows),
        "windows": windows,
        "windowRule": {
            "description": "Recommended POST window for day D: 49 consecutive hourly frames from 12 UTC of D-1 to "
                           "12 UTC of D+1 (start_time = D-1T12:00:00Z). Without target_times the API returns the 9 "
                           "hours 00..21 UTC of D plus 00 UTC of D+1. validDays are the days whose 49 frames are all "
                           "in the cube.",
            "hoursBeforeDay": HOURS_BEFORE_DAY,
            "hoursAfterDay": HOURS_AFTER_DAY,
            "frames": WINDOW_FRAMES,
        },
        "localTime": {"zone": "America/Lima", "utcOffsetHours": -5},
    }
    (OUT / "gfs_test.meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    return times, cube, windows


def nearest_index(axis: np.ndarray, value: float) -> int:
    """Index of the nearest axis value (first one on ties, like numpy argmin in the API)."""
    return int(np.abs(axis - value).argmin())


def export_grid() -> dict[str, np.ndarray]:
    """Write grid.json; return the static arrays."""
    with np.load(STATIC_NPZ) as data:
        static = {k: data[k].copy() for k in ("dem", "wrf_lats", "wrf_lons", "gfs_lats", "gfs_lons")}
    dem, wrf_lats, wrf_lons = static["dem"], static["wrf_lats"], static["wrf_lons"]
    gfs_lats, gfs_lons = static["gfs_lats"], static["gfs_lons"]
    assert dem.shape == (70, 35) and wrf_lats.shape == (70,) and wrf_lons.shape == (35,)
    assert gfs_lats.shape == (17,) and gfs_lons.shape == (13,)
    assert (np.diff(wrf_lats) > 0).all(), "WRF rows must go south to north"
    assert (np.diff(wrf_lons) > 0).all() and (np.diff(gfs_lons) > 0).all(), "columns must go west to east"
    assert (np.diff(gfs_lats) < 0).all(), "GFS rows must go north to south"

    gfs_row = np.array([nearest_index(gfs_lats, float(lat)) for lat in wrf_lats])
    gfs_col = np.array([nearest_index(gfs_lons, float(lon)) for lon in wrf_lons])
    nearest = gfs_row[:, None] * len(gfs_lons) + gfs_col[None, :]

    grid = {
        "source": "app_modelo/artifacts/static.npz (the API's own copy; identical to data/static.npz)",
        "wrf": {
            "rows": 70,
            "cols": 35,
            "rowOrder": "south_to_north",
            "colOrder": "west_to_east",
            "rowOrderNote": "WRF row 0 = south (lat -10.2642), row 69 = north (lat -8.4031); column 0 = west. "
                            "Same as the API (cells ?cells=row:col, forecast grids, point.location.row). To draw "
                            "with north up, draw row 69 - y at screen row y.",
            "lats": f32_list(wrf_lats),
            "lons": f32_list(wrf_lons),
            "dem": np.round(dem.astype(np.float64), 1).tolist(),
            "demUnit": "m",
            "elevationRangeM": [round(float(dem.min()), 1), round(float(dem.max()), 1)],
            "latRange": list(LAT_RANGE),
            "lonRange": list(LON_RANGE),
            "latRangeNote": "Coordinates accepted by point/recommendations: outer pixel centres widened by half a "
                            "pixel (LAT_RANGE/LON_RANGE in app_modelo/service/core/grid.py).",
        },
        "gfs": {
            "rows": 17,
            "cols": 13,
            "rowOrder": "north_to_south",
            "colOrder": "west_to_east",
            "rowOrderNote": "GFS row 0 = north (lat -7.25), row 16 = south (lat -11.25); column 0 = west.",
            "lats": f32_list(gfs_lats),
            "lons": f32_list(gfs_lons),
        },
        "nearestGfs": nearest.tolist(),
        "nearestGfsNote": "For every WRF pixel [row 0 = south][col], the flat index gfsRow*13 + gfsCol of the "
                          "nearest GFS cell (nearest latitude row, nearest longitude column). Used for the 27 km "
                          "blocks view.",
        "kmPerDegreeLat": KM_PER_DEGREE_LAT,
        "kmPerDegreeLonEquator": KM_PER_DEGREE_LON_EQUATOR,
    }
    (OUT / "grid.json").write_text(json.dumps(grid, ensure_ascii=False, separators=(",", ":")))
    return static


def parse_number(text: str) -> float:
    return float(re.sub(r"[^0-9.\-]", "", text.replace("−", "-")))


def export_places(static: dict[str, np.ndarray]) -> list[dict[str, object]]:
    """Copy the README sites table into places.json and check its pixels against the grid."""
    lines = README.read_text().splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("### Lugares de ejemplo"))
    header = next(i for i in range(start, len(lines)) if lines[i].startswith("| Lugar"))
    places: list[dict[str, object]] = []
    for line in lines[header + 2:]:
        if not line.startswith("|"):
            break
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        name, lat, lon, pixel, elevation, distance = cells[:6]
        row, col = (int(x) for x in pixel.split(":"))
        places.append({"name": name, "lat": parse_number(lat), "lon": parse_number(lon), "row": row, "col": col,
                       "elevationM": parse_number(elevation), "distanceKm": parse_number(distance)})
    if not places:
        raise ValueError("No sites found in the README table")

    for place in places:
        lat, lon = float(place["lat"]), float(place["lon"])
        row, col = nearest_index(static["wrf_lats"], lat), nearest_index(static["wrf_lons"], lon)
        if (row, col) != (place["row"], place["col"]):
            raise ValueError(f"{place['name']}: README pixel {place['row']}:{place['col']}, grid gives {row}:{col}")
        if abs(round(float(static["dem"][row, col]), 1) - float(place["elevationM"])) > 0.051:
            raise ValueError(f"{place['name']}: elevation mismatch")
        plat, plon = float(static["wrf_lats"][row]), float(static["wrf_lons"][col])
        dy = (plat - lat) * KM_PER_DEGREE_LAT
        dx = (plon - lon) * KM_PER_DEGREE_LON_EQUATOR * np.cos(np.radians((lat + plat) / 2))
        if abs(float(np.hypot(dx, dy)) - float(place["distanceKm"])) > 0.0011:
            raise ValueError(f"{place['name']}: distance mismatch")

    doc = {
        "source": "app_modelo/README.md, table 'Lugares de ejemplo dentro del dominio' (approximate coordinates; "
                  "row/col = nearest WRF pixel, row 0 = south; elevationM = mean terrain height of that 3 km pixel)",
        "places": places,
    }
    (OUT / "places.json").write_text(json.dumps(doc, ensure_ascii=False, indent=1))
    return places


def verify_against_request(times: list[datetime], cube: np.ndarray, windows: dict[str, dict[str, object]]) -> str:
    """Check the D = 2024-07-10 window of the cube against the API's request example."""
    body = json.loads(REQUEST_EXAMPLE.read_text())
    window = windows["2024-07-10"]
    frames = body["gfs"]["frames"]
    assert body["gfs"]["start_time"] == window["startTime"], (body["gfs"]["start_time"], window)
    assert len(frames) == window["frames"]
    start = int(window["startIndex"])
    sent = np.array([[frame[name] for name in VARIABLES] for frame in frames], dtype=np.float64)  # (49, 4, 17, 13)
    mine = cube[start:start + len(frames)].astype(np.float64).transpose(0, 3, 1, 2)
    max_diff = float(np.abs(sent - mine).max())
    assert max_diff <= 1e-4, max_diff
    # Re-read the written binary file too.
    disk = np.fromfile(OUT / "gfs_test.bin", dtype="<f4").reshape(cube.shape)
    assert np.array_equal(disk, cube)
    return (f"request_example.json: start_time {body['gfs']['start_time']} == cube[{start}] "
            f"{iso(times[start])}; {len(frames)} frames; max |diff| = {max_diff:.3g} (limit 1e-4); "
            f"gfs_test.bin re-read identical")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    times, cube, windows = export_gfs()
    static = export_grid()
    places = export_places(static)
    print(f"gfs_test.bin: shape {cube.shape}, {(OUT / 'gfs_test.bin').stat().st_size} bytes, "
          f"{times[0]:%Y-%m-%d %H} .. {times[-1]:%Y-%m-%d %H} UTC")
    print(f"validDays ({len(windows)}): {', '.join(windows)}")
    print(f"grid.json: {(OUT / 'grid.json').stat().st_size} bytes; places.json: {len(places)} sites")
    print(verify_against_request(times, cube, windows))


if __name__ == "__main__":
    main()
