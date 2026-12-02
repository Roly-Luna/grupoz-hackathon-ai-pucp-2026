"""Loading of the raw competition arrays."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from jadnet.config import DataConfig


@dataclass(frozen=True)
class StaticFields:
    dem: np.ndarray  # (70, 35) metres, row 0 = south
    wrf_lats: np.ndarray  # (70,) ascending (south -> north)
    wrf_lons: np.ndarray  # (35,) ascending (west -> east)
    gfs_lats: np.ndarray  # (17,) descending (north -> south)
    gfs_lons: np.ndarray  # (13,) ascending


@dataclass(frozen=True)
class Series:
    """One hourly series in the original channel-last layout."""

    gfs: np.ndarray  # (N, 17, 13, 4)
    times: np.ndarray  # (N,) 'YYYYMMDDHH' UTC strings
    wrf: np.ndarray | None = None  # (N, 70, 35, 4) target, train only


def load_static(data_dir: Path, cfg: DataConfig) -> StaticFields:
    with np.load(data_dir / cfg.static_file) as st:
        return StaticFields(
            dem=st["dem"].astype(np.float32),
            wrf_lats=st["wrf_lats"].astype(np.float64),
            wrf_lons=st["wrf_lons"].astype(np.float64),
            gfs_lats=st["gfs_lats"].astype(np.float64),
            gfs_lons=st["gfs_lons"].astype(np.float64),
        )


def load_series(path: Path, with_target: bool) -> Series:
    with np.load(path) as arr:
        return Series(
            gfs=arr["X"].astype(np.float32),
            times=arr["times"].astype(str),
            wrf=arr["Y"].astype(np.float32) if with_target else None,
        )


def load_train(data_dir: Path, cfg: DataConfig) -> Series:
    return load_series(data_dir / cfg.train_file, with_target=True)


def load_test(data_dir: Path, cfg: DataConfig) -> Series:
    return load_series(data_dir / cfg.test_file, with_target=False)
