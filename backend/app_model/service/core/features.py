"""GFS predictor fields and stencil indexing shared by the linear models (kernel ridge, MOS, day-view MOS, 00 UTC map).

Every function reproduces, number for number, the training code it was ported from (``jadnet.kridge.make_field``,
``jadnet.kridge._stencil`` and ``jadnet.mos.stencil_groups``). GFS cubes have shape (n, 17, 13, c), row 0 north,
column 0 west, variables RH (%), T (K), U and V (m/s).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from service.core.grid import GFS_SHAPE, StaticGrid
from service.core.timeline import day_numbers

GFS_STEP_DEGREES = 0.25


def _saturation_pressure(temperature: np.ndarray) -> np.ndarray:
    """Saturation vapour pressure (Magnus formula, as in training).

    Args:
        temperature: Air temperature in K.

    Returns:
        Saturation vapour pressure in hPa.
    """
    return 6.112 * np.exp(17.62 * (temperature - 273.15) / (temperature - 30.03))


def _vapour_pressure(rh: np.ndarray, temperature: np.ndarray) -> np.ndarray:
    """Vapour pressure from relative humidity, with RH floored at 1 % (as in training).

    Args:
        rh: Relative humidity in %.
        temperature: Air temperature in K.

    Returns:
        Vapour pressure in hPa.
    """
    return np.maximum(rh, 1.0) / 100.0 * _saturation_pressure(temperature)


def _dew_point(rh: np.ndarray, temperature: np.ndarray) -> np.ndarray:
    """Dew point temperature (inverse Magnus formula, as in training).

    Args:
        rh: Relative humidity in %.
        temperature: Air temperature in K.

    Returns:
        Dew point in K.
    """
    log_ratio = np.log(_vapour_pressure(rh, temperature) / 6.112)
    return 243.12 * log_ratio / (17.62 - log_ratio) + 273.15


def _divergence(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Horizontal divergence du/dx + dv/dy in grid units (y points north, i.e. against the row index).

    Args:
        u: Zonal wind, shape (n, 17, 13).
        v: Meridional wind, shape (n, 17, 13).

    Returns:
        Divergence, shape (n, 17, 13).
    """
    return np.gradient(u, axis=2) - np.gradient(v, axis=1)


POINT_FIELDS: tuple[str, ...] = ("rh", "t", "u", "v", "e", "es", "vpd", "td", "dpd", "spd", "uu", "div")
DAILY_STATISTICS: tuple[str, ...] = ("dmean", "dmax", "dmin", "drange")


def _point_field(name: str, rh: np.ndarray, temperature: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Compute a field that depends only on the four GFS variables of the same frame.

    Args:
        name: One of ``POINT_FIELDS``.
        rh: Relative humidity in %, shape (n, 17, 13).
        temperature: Air temperature in K, shape (n, 17, 13).
        u: Zonal wind in m/s, shape (n, 17, 13).
        v: Meridional wind in m/s, shape (n, 17, 13).

    Returns:
        The field, shape (n, 17, 13).

    Raises:
        KeyError: If the name is unknown.
    """
    match name:
        case "rh":
            return rh
        case "t":
            return temperature
        case "u":
            return u
        case "v":
            return v
        case "e":
            return _vapour_pressure(rh, temperature)
        case "es":
            return _saturation_pressure(temperature)
        case "vpd":
            return _saturation_pressure(temperature) - _vapour_pressure(rh, temperature)
        case "td":
            return _dew_point(rh, temperature)
        case "dpd":
            return temperature - _dew_point(rh, temperature)
        case "spd":
            return np.sqrt(u * u + v * v)
        case "uu":
            return u * np.abs(u)
        case "div":
            return _divergence(u, v)
    raise KeyError(name)


def _daily_statistic(statistic: str, field: np.ndarray, times: pd.DatetimeIndex) -> np.ndarray:
    """Replace every value by a statistic over the frames of the same UTC day.

    Args:
        statistic: One of ``DAILY_STATISTICS``.
        field: Field values, shape (n, d).
        times: Valid time of every frame, length n.

    Returns:
        The daily statistic broadcast back to every frame, shape (n, d).
    """
    grouped = pd.DataFrame(field).groupby(day_numbers(times))
    if statistic == "drange":
        return grouped.transform("max").to_numpy() - grouped.transform("min").to_numpy()
    return grouped.transform(statistic[1:]).to_numpy()


def make_field(name: str, cube: np.ndarray, times: pd.DatetimeIndex) -> np.ndarray:
    """Compute one GFS predictor field on the coarse grid for every frame.

    Names are a point field (``rh``, ``t``, ``u``, ``v``, ``e``, ``es``, ``vpd``, ``td``, ``dpd``, ``spd``, ``uu``,
    ``div``) or an operator applied to another name: ``gx:<name>`` (west-east gradient), ``gy:<name>`` (south-north
    gradient), ``dmean:``, ``dmax:``, ``dmin:``, ``drange:`` (statistic over the frames of the same UTC day).

    Args:
        name: Field name, possibly with operators (e.g. ``"gx:t"``, ``"drange:rh"``).
        cube: GFS fields, shape (n, 17, 13, 4): RH (%), T (K), U, V (m/s).
        times: Valid time of every frame, length n (only daily statistics use it).

    Returns:
        Field values, shape (n, 221), float64; column index = row * 13 + column of the GFS grid.

    Raises:
        KeyError: If the name or one of its operators is unknown.
    """
    n = len(cube)
    if ":" in name:
        operator, inner = name.split(":", 1)
        field = make_field(inner, cube, times)
        if operator == "gx":
            return np.gradient(field.reshape(n, *GFS_SHAPE), axis=2).reshape(n, -1)
        if operator == "gy":
            return -np.gradient(field.reshape(n, *GFS_SHAPE), axis=1).reshape(n, -1)
        if operator in DAILY_STATISTICS:
            return _daily_statistic(operator, field, times)
        raise KeyError(name)
    rh, temperature, u, v = (cube[..., i].astype(np.float64) for i in range(4))
    return _point_field(name, rh, temperature, u, v).reshape(n, -1)


def enclosing_cells(grid: StaticGrid) -> tuple[np.ndarray, np.ndarray]:
    """GFS cell (north-west corner) that encloses every WRF row and column.

    Args:
        grid: The static grid of the domain.

    Returns:
        GFS row index of every WRF row, shape (70,), and GFS column index of every WRF column, shape (35,).
    """
    gfs_lats, gfs_lons = grid.gfs_lats.astype(float), grid.gfs_lons.astype(float)
    rows = np.floor((gfs_lats[0] - grid.wrf_lats.astype(float)) / GFS_STEP_DEGREES).astype(int)
    cols = np.floor((grid.wrf_lons.astype(float) - gfs_lons[0]) / GFS_STEP_DEGREES).astype(int)
    return np.clip(rows, 0, len(gfs_lats) - 2), np.clip(cols, 0, len(gfs_lons) - 2)


def stencil_offsets(half: int) -> np.ndarray:
    """Cell offsets of a (2 half) x (2 half) stencil relative to the enclosing cell.

    Args:
        half: Half width of the stencil (1 -> 2 x 2 cells, 2 -> 4 x 4 cells).

    Returns:
        Integer offsets ``-(half - 1) .. half``, shape (2 half,).
    """
    return np.arange(-(half - 1), half + 1)


def stencil_groups(grid: StaticGrid, half: int) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Group the WRF pixels by enclosing GFS cell, with the stencil of GFS cells around each group.

    Args:
        grid: The static grid of the domain.
        half: Half width of the stencil (2 -> 4 x 4 cells).

    Returns:
        One tuple per group, in training order: flat WRF pixel indices (row * 35 + column), GFS rows of the stencil
        and GFS columns of the stencil (edge cells repeated where the stencil leaves the grid).
    """
    row_of, col_of = enclosing_cells(grid)
    offsets = stencil_offsets(half)
    groups = []
    for row in np.unique(row_of):
        for col in np.unique(col_of):
            pixels = np.flatnonzero(((row_of == row)[:, None] & (col_of == col)[None, :]).ravel())
            if len(pixels):
                groups.append((pixels, np.clip(row + offsets, 0, GFS_SHAPE[0] - 1),
                               np.clip(col + offsets, 0, GFS_SHAPE[1] - 1)))
    return groups


def stencil_cells(cube: np.ndarray, grid: StaticGrid, variable: int, half: int) -> np.ndarray:
    """Values of one GFS variable at the (2 half) x (2 half) cells around every WRF pixel.

    Args:
        cube: GFS fields, shape (n, 17, 13, c).
        grid: The static grid of the domain.
        variable: Channel of ``cube`` to read.
        half: Half width of the stencil.

    Returns:
        Stencil values, shape (n, (2 half)^2, 70, 35); the stencil axis runs over (row offset, column offset).
    """
    row_of, col_of = enclosing_cells(grid)
    offsets = stencil_offsets(half)
    return np.stack([cube[:, np.clip(row_of + dr, 0, cube.shape[1] - 1)][:, :, np.clip(col_of + dc, 0, cube.shape[2] - 1)]
                     [..., variable] for dr in offsets for dc in offsets], 1)
