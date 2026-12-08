from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src.config import DataConfig
from src.data.io import Series, StaticFields
from src.data.preprocessing import (
    Normalizer,
    context_indices,
    evaluation_hour_mask,
    parse_times,
    regrid_bilinear,
    static_channels,
    time_features,
    to_channels_first,
)

# Training sd of the five derived fields. A fixed constant of the original code: never recompute it from data.
DERIVED_SCALE = np.array([3.7, 3.2, 1.4, 2.0, 5.8], dtype=np.float32)
DERIVED_NAMES: tuple[str, ...] = ("dT_dx", "dT_dy", "divergence", "speed_minus_2.5", "u_abs_u")


@dataclass
class PreparedSeries:
    """All tensors of one hourly series, aligned on the WRF grid (row 0 = south).

    Attributes:
        times: Datetime index.
        base: (N, 4, H, W) interpolated GFS, physical units.
        inputs: (N, 4, H, W) interpolated GFS, standardized.
        context: (N, k) row indices of the GFS hours used as input (IC slot last).
        time_features: (N, 2) [DoY, HoD].
        static: (S, H, W) static channels.
        coarse: (N, 4, 17, 13) full-domain GFS, standardized (row 0 = north).
        targets: (N, 4, H, W) WRF, physical units (train only).
        residual_targets: (N, 4, H, W) standardized WRF - base (train only).
        extra: (N, E, H, W) extra per-hour input channels (derived fields).
        target_context: (N, m) row indices of the hours t + out_offsets (multi-hour targets).
    """

    times: pd.DatetimeIndex
    base: torch.Tensor
    inputs: torch.Tensor
    context: torch.Tensor
    time_features: torch.Tensor
    static: torch.Tensor
    coarse: torch.Tensor | None = None
    targets: torch.Tensor | None = None
    residual_targets: torch.Tensor | None = None
    extra: torch.Tensor | None = None
    target_context: torch.Tensor | None = None

    @property
    def eval_mask(self) -> np.ndarray:
        """(N,) mask of the scored hours."""
        return evaluation_hour_mask(self.times)

    @property
    def num_input_channels(self) -> int:
        """Channels of the network input ``x``."""
        extra = 0 if self.extra is None else self.extra.shape[1]
        return self.inputs.shape[1] * self.context.shape[1] + self.static.shape[0] + extra

    @property
    def num_coarse_channels(self) -> int:
        """Channels of the full-domain encoder input (0 without it)."""
        return 0 if self.coarse is None else self.coarse.shape[1] * self.context.shape[1]


@dataclass
class TrainingData:
    """Prepared training series of a full-data fit.

    Attributes:
        series: The prepared series.
        train_idx: Training rows (all rows in full-data mode).
        val_idx: Validation rows (always empty here).
        normalizer: Normalizer fitted on ``train_idx``.
    """

    series: PreparedSeries
    train_idx: np.ndarray
    val_idx: np.ndarray
    normalizer: Normalizer


def interpolate_gfs(
    series: Series,
    static: StaticFields,
) -> np.ndarray:
    """Bilinear GFS on the WRF grid.

    Args:
        series: Raw series.
        static: Static grids.

    Returns:
        (N, 4, 70, 35) float32.
    """
    return regrid_bilinear(series.gfs, static.gfs_lats, static.gfs_lons, static.wrf_lats, static.wrf_lons)


def derived_channels(
    series: Series,
    static: StaticFields,
) -> np.ndarray:
    """dT/dx, dT/dy, divergence, wind speed and U|U| of the coarse GFS (row 0 = north), on the WRF grid.

    Args:
        series: Raw series.
        static: Static grids.

    Returns:
        (N, 5, H, W) float32, divided by the fixed :data:`DERIVED_SCALE`.
    """
    temp, u, v = (series.gfs[..., i].astype(np.float32) for i in (1, 2, 3))
    fields = (
        np.stack(
            [
                np.gradient(temp, axis=2),
                -np.gradient(temp, axis=1),
                np.gradient(u, axis=2) - np.gradient(v, axis=1),
                np.sqrt(u * u + v * v) - 2.5,
                u * np.abs(u),
            ],
            axis=-1,
        )
        / DERIVED_SCALE
    )
    return regrid_bilinear(fields, static.gfs_lats, static.gfs_lons, static.wrf_lats, static.wrf_lons).astype(
        np.float32
    )


def first_hour_of_day(
    times: pd.DatetimeIndex,
) -> np.ndarray:
    """Index of the first available hour of each sample's UTC day (00 UTC unless the series has a gap there).

    Args:
        times: Datetime index.

    Returns:
        (N,) int64 row indices.
    """
    return pd.Series(np.arange(len(times))).groupby(times.normalize().values).transform("min").to_numpy()


def member_context(
    times: pd.DatetimeIndex,
    cfg: DataConfig,
) -> np.ndarray:
    """Context rows of every sample: the offsets, plus the first hour of the day when ``initial_state``.

    Args:
        times: Datetime index.
        cfg: Data config.

    Returns:
        (N, k) int64 row indices (oldest slot first, IC slot last).
    """
    context = torch.from_numpy(context_indices(times, cfg.context_offsets))
    if cfg.initial_state:  # last context slot = WRF initial condition of the day
        context = torch.cat([context, torch.as_tensor(first_hour_of_day(times).copy())[:, None]], dim=1)
    return context.numpy()


def build_series(
    series: Series,
    base: np.ndarray,
    static: StaticFields,
    normalizer: Normalizer,
    cfg: DataConfig,
    out_offsets: list[int] | None = None,
) -> PreparedSeries:
    """Build every tensor of one series.

    Args:
        series: Raw series.
        base: (N, 4, H, W) bilinear GFS (network inputs and corrected field).
        static: Static grids.
        normalizer: Normalizer fitted on the training rows.
        cfg: Data config.
        out_offsets: Output hour offsets of a multi-hour model (None or [0] = single hour).

    Returns:
        The prepared series.
    """
    times = parse_times(series.times)
    if cfg.use_static:
        static_ch = static_channels(
            static.dem, static.wrf_lats, static.wrf_lons, normalizer.dem_mean, normalizer.dem_std
        )
    else:
        static_ch = np.zeros((0, *static.dem.shape), dtype=np.float32)

    prepared = PreparedSeries(
        times=times,
        base=torch.from_numpy(base),
        inputs=torch.from_numpy(normalizer.normalize_input(base)),
        context=torch.from_numpy(member_context(times, cfg)),
        time_features=torch.from_numpy(time_features(times)),
        static=torch.from_numpy(static_ch),
    )
    if out_offsets and len(out_offsets) > 1:
        prepared.target_context = torch.from_numpy(context_indices(times, out_offsets))
    if cfg.use_coarse_gfs:
        prepared.coarse = torch.from_numpy(normalizer.normalize_coarse(to_channels_first(series.gfs)))
    if cfg.derived_fields:
        prepared.extra = torch.from_numpy(derived_channels(series, static))
    if series.wrf is not None:
        targets = to_channels_first(series.wrf)
        prepared.targets = torch.from_numpy(targets)
        prepared.residual_targets = torch.from_numpy(normalizer.normalize_residual(targets - prepared.base.numpy()))
    return prepared


def fit_normalizer(
    train: Series,
    static: StaticFields,
    base: np.ndarray,
    train_idx: np.ndarray,
) -> Normalizer:
    """Fit the normalizer on the training rows (shared by ``src.process`` and the training).

    Args:
        train: Raw training series (with ``wrf``).
        static: Static grids.
        base: (N, 4, H, W) bilinear GFS of ``train``.
        train_idx: Training rows.

    Returns:
        The fitted normalizer.
    """
    targets = to_channels_first(train.wrf[train_idx])
    coarse = to_channels_first(train.gfs[train_idx])
    return Normalizer.fit(base[train_idx], targets, static.dem, coarse)


def prepare_training_data(
    train: Series,
    static: StaticFields,
    cfg: DataConfig,
    out_offsets: list[int] | None = None,
) -> TrainingData:
    """Regrid and fit the normalizer for a full-data fit (every hour trains, no validation set).

    Args:
        train: Raw training series.
        static: Static grids.
        cfg: Data config.
        out_offsets: Output hour offsets of a multi-hour model.

    Returns:
        The prepared training data.
    """
    base = interpolate_gfs(train, static)
    times = parse_times(train.times)
    train_idx, val_idx = np.flatnonzero(np.ones(len(times), dtype=bool)), np.array([], dtype=np.int64)
    normalizer = fit_normalizer(train, static, base, train_idx)
    series = build_series(train, base, static, normalizer, cfg, out_offsets=out_offsets)
    return TrainingData(series=series, train_idx=train_idx, val_idx=val_idx, normalizer=normalizer)


def prepare_test_data(
    test: Series,
    static: StaticFields,
    normalizer: Normalizer,
    cfg: DataConfig,
    out_offsets: list[int] | None = None,
) -> PreparedSeries:
    """Prepare the test series alone (never concatenated with train) with the TRAIN normalizer.

    Args:
        test: Raw test series.
        static: Static grids.
        normalizer: Normalizer of the training data.
        cfg: Data config.
        out_offsets: Output hour offsets of a multi-hour model.

    Returns:
        The prepared test series.
    """
    base = interpolate_gfs(test, static)
    return build_series(test, base, static, normalizer, cfg, out_offsets=out_offsets)


class DownscalingDataset(Dataset):
    """Sample i -> input stack [IGFS(t+o for o in offsets), static, extra], full-domain GFS, time, residual target.

    With ``mixup_alpha`` every sample is blended with a random partner at the same UTC hour (within
    ``mixup_max_days`` days); the randomness runs in the DataLoader workers (torch RNG of each worker).
    """

    def __init__(
        self,
        series: PreparedSeries,
        indices: np.ndarray,
        mixup_alpha: float | None = None,
        mixup_extrapolate: float = 0.0,
        mixup_max_days: int | None = None,
        mixup_hour_window: int = 0,
        multi_target: bool = False,
    ) -> None:
        """Index the samples and build the mixup partner pools.

        Args:
            series: Prepared series.
            indices: Rows of the series that form the dataset.
            mixup_alpha: Beta(alpha, alpha) parameter (None disables mixup).
            mixup_extrapolate: Stretch of lambda beyond [0, 1].
            mixup_max_days: Maximum distance in days between partners (None = any).
            mixup_hour_window: Partners may come from hours h - w .. h + w (never 00 UTC).
            multi_target: Stack the residuals of the hours t + out_offsets as target.
        """
        self.series = series
        self.indices = torch.as_tensor(indices, dtype=torch.long)
        self.mixup_alpha, self.mixup_extrapolate, self.mixup_max_days = mixup_alpha, mixup_extrapolate, mixup_max_days
        # Training set of a multi-hour model: "y" stacks the residuals of the hours t + out_offsets (slot-major).
        self.multi_target = multi_target and series.target_context is not None
        if mixup_alpha:
            hour = torch.as_tensor(np.array(series.times.hour))[self.indices]
            self.day = torch.as_tensor(np.asarray((series.times.normalize() - series.times.min().normalize()).days))
            w = mixup_hour_window  # 00 UTC (initial condition, closed form) is only ever mixed with 00 UTC
            self.same_hour = {
                h: self.indices[hour == h]
                if h == 0 or not w
                else self.indices[(hour >= max(1, h - w)) & (hour <= h + w)]
                for h in hour.unique().tolist()
            }

    def __len__(self) -> int:
        """Number of samples.

        Returns:
            The dataset length.
        """
        return len(self.indices)

    def __getitem__(
        self,
        item: int,
    ) -> dict[str, torch.Tensor]:
        """One (possibly mixed) sample.

        Args:
            item: Position in the dataset.

        Returns:
            Dict with ``x``, ``time``, ``index`` and, when available, ``coarse`` and ``y``.
        """
        sample = self._sample(self.indices[item])
        if not self.mixup_alpha:
            return sample
        idx = sample["index"]
        pool = self.same_hour[int(sample["time"][1])]
        if self.mixup_max_days is not None:
            pool = pool[(self.day[pool] - self.day[idx]).abs() <= self.mixup_max_days]
        partner = self._sample(pool[torch.randint(len(pool), ()).item()])
        lam = torch.distributions.Beta(self.mixup_alpha, self.mixup_alpha).sample()
        lam = lam * (1 + 2 * self.mixup_extrapolate) - self.mixup_extrapolate
        for key in ("x", "coarse", "y"):
            if key in sample:
                sample[key] = torch.lerp(partner[key], sample[key], lam)
        sample["time"] = torch.lerp(
            partner["time"], sample["time"], lam
        )  # the hour only differs with mixup_hour_window
        return sample

    def _sample(
        self,
        idx: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """The un-mixed sample of one series row.

        Args:
            idx: Row of the series (0-d tensor).

        Returns:
            The sample dict.
        """
        s = self.series
        hours = s.context[idx]
        dynamic = s.inputs[hours].flatten(0, 1)  # (k*4, H, W), oldest hour first
        fields = [dynamic, s.static] if s.extra is None else [dynamic, s.static, s.extra[idx]]
        sample = {
            "x": torch.cat(fields, dim=0),
            "time": s.time_features[idx],
            "index": idx,
        }
        if s.coarse is not None:
            sample["coarse"] = s.coarse[hours].flatten(0, 1)  # (k*4, 17, 13)
        if s.residual_targets is not None:
            sample["y"] = (
                s.residual_targets[s.target_context[idx]].flatten(0, 1)
                if self.multi_target
                else s.residual_targets[idx]
            )
        return sample
