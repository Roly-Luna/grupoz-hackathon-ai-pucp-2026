from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

EVALUATION_HOURS: tuple[int, ...] = (0, 3, 6, 9, 12, 15, 18, 21)


# ----------------------------------------------------------------------------- regridding
def regrid_bilinear(
    fields: np.ndarray,
    src_lats: np.ndarray,
    src_lons: np.ndarray,
    dst_lats: np.ndarray,
    dst_lons: np.ndarray,
) -> np.ndarray:
    """Bilinear interpolation of (N, Hs, Ws, C) fields onto a regular (dst_lats, dst_lons) grid.

    Source rows may be in any latitude order (GFS row 0 = north); the output follows the
    order of ``dst_lats`` (WRF row 0 = south).

    Args:
        fields: (N, Hs, Ws, C) source fields.
        src_lats: (Hs,) source latitudes.
        src_lons: (Ws,) source longitudes.
        dst_lats: (Hd,) destination latitudes.
        dst_lons: (Wd,) destination longitudes.

    Returns:
        Channel-first (N, C, Hd, Wd) float32 fields.

    Raises:
        ValueError: If the destination grid is not inside the source grid.
    """
    lat_order = np.argsort(src_lats)
    lon_order = np.argsort(src_lons)
    fields = fields[:, lat_order][:, :, lon_order]
    lats, lons = src_lats[lat_order], src_lons[lon_order]

    if dst_lats.min() < lats[0] or dst_lats.max() > lats[-1]:
        raise ValueError("Destination latitudes fall outside the source grid")
    if dst_lons.min() < lons[0] or dst_lons.max() > lons[-1]:
        raise ValueError("Destination longitudes fall outside the source grid")

    fy = np.interp(dst_lats, lats, np.arange(len(lats)))
    fx = np.interp(dst_lons, lons, np.arange(len(lons)))
    y0 = np.clip(np.floor(fy).astype(int), 0, len(lats) - 2)
    x0 = np.clip(np.floor(fx).astype(int), 0, len(lons) - 2)
    wy = (fy - y0)[None, :, None, None]
    wx = (fx - x0)[None, None, :, None]

    rows0, rows1 = fields[:, y0], fields[:, y0 + 1]
    top = rows0[:, :, x0] * (1 - wx) + rows0[:, :, x0 + 1] * wx
    bottom = rows1[:, :, x0] * (1 - wx) + rows1[:, :, x0 + 1] * wx
    out = top * (1 - wy) + bottom * wy
    return np.ascontiguousarray(out.transpose(0, 3, 1, 2), dtype=np.float32)


def to_channels_first(
    fields: np.ndarray,
) -> np.ndarray:
    """(N, H, W, C) -> contiguous (N, C, H, W) float32.

    Args:
        fields: Channel-last fields.

    Returns:
        Channel-first float32 fields.
    """
    return np.ascontiguousarray(fields.transpose(0, 3, 1, 2), dtype=np.float32)


# ----------------------------------------------------------------------------- time
def parse_times(
    times: Sequence[str],
) -> pd.DatetimeIndex:
    """Parse ``YYYYMMDDHH`` strings (UTC).

    Args:
        times: Time strings.

    Returns:
        The datetime index.
    """
    return pd.DatetimeIndex(pd.to_datetime(np.asarray(times, dtype=str), format="%Y%m%d%H"))


def time_features(
    dt: pd.DatetimeIndex,
) -> np.ndarray:
    """(N, 2) float32 with [day-of-year, hour-of-day] (UTC).

    Args:
        dt: Datetime index.

    Returns:
        The time features.
    """
    return np.stack([dt.day_of_year, dt.hour], axis=1).astype(np.float32)


def evaluation_hour_mask(
    dt: pd.DatetimeIndex,
) -> np.ndarray:
    """Mask of the scored hours (00, 03, ..., 21 UTC).

    Args:
        dt: Datetime index.

    Returns:
        (N,) boolean mask.
    """
    return np.isin(dt.hour, EVALUATION_HOURS)


def context_indices(
    dt: pd.DatetimeIndex,
    offsets: Sequence[int],
) -> np.ndarray:
    """(N, k) indices of the GFS hours t+o for each offset o (e.g. [-2, ..., 2]).

    GFS is a forecast, so hours t+1, t+2 are already issued at time t: future offsets are
    legitimate operational inputs. When hour t+o is missing (series gaps / borders), the
    closest available hour between t+o and t is repeated, as recommended by the organizers.

    Args:
        dt: Datetime index (hours are looked up by clock, never by row).
        offsets: Hour offsets.

    Returns:
        (N, k) int64 row indices.
    """
    # Unit-agnostic (pandas 3 may store datetimes in s/us instead of ns).
    hours = ((dt - pd.Timestamp("1970-01-01")) // pd.Timedelta(hours=1)).tolist()
    position = {h: i for i, h in enumerate(hours)}
    out = np.empty((len(hours), len(offsets)), dtype=np.int64)
    for i, hour in enumerate(hours):
        for j, offset in enumerate(offsets):
            step = -1 if offset > 0 else 1
            out[i, j] = next(position[hour + o] for o in range(offset, step, step) if hour + o in position)
    return out


def chronological_split(
    dt: pd.DatetimeIndex,
    val_days: int,
    embargo_hours: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Train = everything before (val_start - embargo); validation = last ``val_days`` days.

    Used only to document the U-Net validation modes in ``processed/splits.json``.

    Args:
        dt: Datetime index.
        val_days: Number of validation days at the end of the series.
        embargo_hours: Hours dropped before the validation start.

    Returns:
        (train rows, validation rows).

    Raises:
        ValueError: If a partition is empty.
    """
    val_start = dt.max().normalize() - pd.Timedelta(days=val_days - 1)
    train_end = val_start - pd.Timedelta(hours=embargo_hours)
    train_idx = np.flatnonzero(dt < train_end)
    val_idx = np.flatnonzero(dt >= val_start)
    if len(train_idx) == 0 or len(val_idx) == 0:
        raise ValueError("Chronological split produced an empty partition")
    return train_idx, val_idx


# ----------------------------------------------------------------------------- static
def _unit(
    values: np.ndarray,
) -> np.ndarray:
    """Scale values linearly to [-1, 1] by their own min / max.

    Args:
        values: 1-D coordinates.

    Returns:
        Scaled coordinates.
    """
    return 2 * (values - values.min()) / (values.max() - values.min()) - 1


def static_channels(
    dem: np.ndarray,
    lats: np.ndarray,
    lons: np.ndarray,
    dem_mean: float,
    dem_std: float,
) -> np.ndarray:
    """(3, H, W): standardized DEM + latitude / longitude scaled to [-1, 1].

    Args:
        dem: (H, W) elevation in metres.
        lats: (H,) WRF latitudes.
        lons: (W,) WRF longitudes.
        dem_mean: Normalizer DEM mean.
        dem_std: Normalizer DEM standard deviation.

    Returns:
        (3, H, W) float32 static channels.
    """
    lat_grid, lon_grid = np.meshgrid(_unit(lats), _unit(lons), indexing="ij")
    dem_norm = (dem - dem_mean) / dem_std
    return np.stack([dem_norm, lat_grid, lon_grid]).astype(np.float32)


# ----------------------------------------------------------------------------- normalization
@dataclass
class Normalizer:
    """Per-variable standardization of interpolated inputs and WRF - IGFS residuals (JADNet Eq. 3-5).

    Attributes:
        input_mean: Mean of the bilinear GFS per variable.
        input_std: Standard deviation of the bilinear GFS per variable.
        residual_mean: Mean of WRF - bilinear GFS per variable.
        residual_std: Standard deviation of WRF - bilinear GFS per variable.
        dem_mean: DEM mean (float32 accumulation, as in the original).
        dem_std: DEM standard deviation.
        coarse_mean: Mean of the raw GFS over its full 17x13 domain per variable.
        coarse_std: Standard deviation of the raw GFS per variable.
    """

    input_mean: list[float]
    input_std: list[float]
    residual_mean: list[float]
    residual_std: list[float]
    dem_mean: float
    dem_std: float
    coarse_mean: list[float]
    coarse_std: list[float]

    @classmethod
    def fit(
        cls,
        base: np.ndarray,
        target: np.ndarray,
        dem: np.ndarray,
        coarse: np.ndarray,
    ) -> Normalizer:
        """Fit on the TRAINING rows only.

        Args:
            base: (N, C, H, W) interpolated GFS.
            target: (N, C, H, W) WRF.
            dem: (H, W) elevation.
            coarse: (N, C, h, w) raw GFS.

        Returns:
            The fitted normalizer.
        """
        axes = (0, 2, 3)
        residual = target.astype(np.float64) - base.astype(np.float64)
        return cls(
            input_mean=base.mean(axis=axes, dtype=np.float64).tolist(),
            input_std=base.std(axis=axes, dtype=np.float64).tolist(),
            residual_mean=residual.mean(axis=axes).tolist(),
            residual_std=residual.std(axis=axes).tolist(),
            dem_mean=float(dem.mean()),
            dem_std=float(dem.std()),
            coarse_mean=coarse.mean(axis=axes, dtype=np.float64).tolist(),
            coarse_std=coarse.std(axis=axes, dtype=np.float64).tolist(),
        )

    @staticmethod
    def _view(
        values: list[float],
    ) -> np.ndarray:
        """Per-variable values as a broadcastable (1, C, 1, 1) float32 array.

        Args:
            values: One value per variable.

        Returns:
            The array.
        """
        return np.asarray(values, dtype=np.float32)[None, :, None, None]

    def normalize_input(
        self,
        base: np.ndarray,
    ) -> np.ndarray:
        """Standardize the interpolated GFS.

        Args:
            base: (N, C, H, W) bilinear GFS.

        Returns:
            Standardized float32 fields.
        """
        return ((base - self._view(self.input_mean)) / self._view(self.input_std)).astype(np.float32)

    def normalize_coarse(
        self,
        coarse: np.ndarray,
    ) -> np.ndarray:
        """Standardize the raw full-domain GFS.

        Args:
            coarse: (N, C, h, w) raw GFS.

        Returns:
            Standardized float32 fields.
        """
        return ((coarse - self._view(self.coarse_mean)) / self._view(self.coarse_std)).astype(np.float32)

    def normalize_residual(
        self,
        residual: np.ndarray,
    ) -> np.ndarray:
        """Standardize WRF - base residuals.

        Args:
            residual: (N, C, H, W) residuals.

        Returns:
            Standardized float32 residuals.
        """
        return ((residual - self._view(self.residual_mean)) / self._view(self.residual_std)).astype(np.float32)

    def to_dict(self) -> dict[str, list[float] | float]:
        """Plain dict (stored in checkpoints and ``standardization.json``).

        Returns:
            The field values.
        """
        return asdict(self)

    @classmethod
    def from_dict(
        cls,
        values: dict[str, Any],
    ) -> Normalizer:
        """Rebuild from :meth:`to_dict` output.

        Args:
            values: The field values.

        Returns:
            The normalizer.
        """
        return cls(**values)
