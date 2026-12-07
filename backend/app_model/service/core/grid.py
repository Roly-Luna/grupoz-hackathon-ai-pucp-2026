"""The two fixed grids of the model (GFS 17 x 13 and WRF 70 x 35) and the bilinear interpolation between them."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

GFS_SHAPE: tuple[int, int] = (17, 13)
WRF_SHAPE: tuple[int, int] = (70, 35)
PIXELS: int = WRF_SHAPE[0] * WRF_SHAPE[1]
VARIABLES: tuple[str, ...] = ("rh", "t", "u", "v")
RH_RANGE: tuple[float, float] = (0.0, 100.0)
# Site coordinates the model accepts: the outer WRF pixel centres of static.npz (latitude -10.2642 to -8.4031,
# longitude -78.033 to -77.1036) widened by half the mean pixel step (0.02697° and 0.02734°), rounded inward to four
# decimals so that both ends are accepted. tests/test_api.py checks them against static.npz.
LAT_RANGE: tuple[float, float] = (-10.2776, -8.3897)
LON_RANGE: tuple[float, float] = (-78.0466, -77.0900)
# Terrain height of the lowest WRF pixel of static.npz (115.27 m) rounded up: the smallest elevation limit that still
# keeps a pixel.
LOWEST_PIXEL_M: float = 115.3


@dataclass(frozen=True)
class StaticGrid:
    """Constant fields of the domain, read from ``static.npz``.

    Attributes:
        dem: Terrain height in metres on the WRF grid, shape (70, 35); row 0 is the south, column 0 the west.
        wrf_lats: Latitude of every WRF row, shape (70,), south to north.
        wrf_lons: Longitude of every WRF column, shape (35,), west to east.
        gfs_lats: Latitude of every GFS row, shape (17,), north to south.
        gfs_lons: Longitude of every GFS column, shape (13,), west to east.
    """

    dem: np.ndarray
    wrf_lats: np.ndarray
    wrf_lons: np.ndarray
    gfs_lats: np.ndarray
    gfs_lons: np.ndarray

    @classmethod
    def load(cls, path: Path) -> StaticGrid:
        """Read the grid from a ``static.npz`` file.

        Args:
            path: Location of ``static.npz`` (keys dem, wrf_lats, wrf_lons, gfs_lats, gfs_lons).

        Returns:
            The loaded grid.
        """
        with np.load(path) as data:
            return cls(**{key: data[key].copy() for key in ("dem", "wrf_lats", "wrf_lons", "gfs_lats", "gfs_lons")})


def regrid_bilinear(cube: np.ndarray, grid: StaticGrid) -> np.ndarray:
    """Interpolate GFS fields bilinearly onto the WRF grid (identical to the training code).

    Args:
        cube: GFS fields, shape (n, 17, 13, c), row 0 north.
        grid: The static grid with both sets of coordinates.

    Returns:
        Channel-first WRF-grid fields, shape (n, c, 70, 35), float32, row 0 south.

    Raises:
        ValueError: If the WRF grid falls outside the GFS grid.
    """
    lat_order, lon_order = np.argsort(grid.gfs_lats), np.argsort(grid.gfs_lons)
    fields = cube[:, lat_order][:, :, lon_order]
    lats, lons = grid.gfs_lats[lat_order], grid.gfs_lons[lon_order]
    if grid.wrf_lats.min() < lats[0] or grid.wrf_lats.max() > lats[-1]:
        raise ValueError("Destination latitudes fall outside the source grid")
    if grid.wrf_lons.min() < lons[0] or grid.wrf_lons.max() > lons[-1]:
        raise ValueError("Destination longitudes fall outside the source grid")
    fy = np.interp(grid.wrf_lats, lats, np.arange(len(lats)))
    fx = np.interp(grid.wrf_lons, lons, np.arange(len(lons)))
    y0 = np.clip(np.floor(fy).astype(int), 0, len(lats) - 2)
    x0 = np.clip(np.floor(fx).astype(int), 0, len(lons) - 2)
    wy = (fy - y0)[None, :, None, None]
    wx = (fx - x0)[None, None, :, None]
    rows0, rows1 = fields[:, y0], fields[:, y0 + 1]
    top = rows0[:, :, x0] * (1 - wx) + rows0[:, :, x0 + 1] * wx
    bottom = rows1[:, :, x0] * (1 - wx) + rows1[:, :, x0 + 1] * wx
    out = top * (1 - wy) + bottom * wy
    return np.ascontiguousarray(out.transpose(0, 3, 1, 2), dtype=np.float32)
