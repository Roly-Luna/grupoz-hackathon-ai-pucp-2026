from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class StaticFields:
    """Static grids of ``static.npz``.

    Attributes:
        dem: (70, 35) elevation in metres, float32, row 0 = south.
        wrf_lats: (70,) ascending (south -> north), float64.
        wrf_lons: (35,) ascending (west -> east), float64.
        gfs_lats: (17,) descending (north -> south), float64.
        gfs_lons: (13,) ascending, float64.
    """

    dem: np.ndarray
    wrf_lats: np.ndarray
    wrf_lons: np.ndarray
    gfs_lats: np.ndarray
    gfs_lons: np.ndarray


@dataclass(frozen=True)
class Series:
    """One hourly series in the original channel-last layout.

    Attributes:
        gfs: (N, 17, 13, 4) GFS fields, float32.
        times: (N,) ``YYYYMMDDHH`` UTC strings.
        wrf: (N, 70, 35, 4) WRF target, float32 (train only).
    """

    gfs: np.ndarray
    times: np.ndarray
    wrf: np.ndarray | None = None


def load_static(
    path: Path,
) -> StaticFields:
    """Load ``static.npz``; coordinates are promoted to float64 (this changes the interpolation weights).

    Args:
        path: Path of ``static.npz``.

    Returns:
        The static fields.
    """
    with np.load(path) as st:
        return StaticFields(
            dem=st["dem"].astype(np.float32),
            wrf_lats=st["wrf_lats"].astype(np.float64),
            wrf_lons=st["wrf_lons"].astype(np.float64),
            gfs_lats=st["gfs_lats"].astype(np.float64),
            gfs_lons=st["gfs_lons"].astype(np.float64),
        )


def load_series(
    path: Path,
    with_target: bool,
) -> Series:
    """Load ``train.npz`` (with ``Y``) or ``test.npz`` (without).

    Args:
        path: Path of the npz file.
        with_target: Also load the WRF target ``Y``.

    Returns:
        The series.
    """
    with np.load(path) as arr:
        return Series(
            gfs=arr["X"].astype(np.float32),
            times=arr["times"].astype(str),
            wrf=arr["Y"].astype(np.float32) if with_target else None,
        )


def subset_series(
    series: Series,
    rows: np.ndarray | slice,
) -> Series:
    """Rows of a series (used by tests and smoke checks).

    Args:
        series: The series.
        rows: Row indices or a slice.

    Returns:
        A new series with the selected rows.
    """
    return Series(
        gfs=series.gfs[rows],
        times=series.times[rows],
        wrf=None if series.wrf is None else series.wrf[rows],
    )
