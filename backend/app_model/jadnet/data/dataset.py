"""Model-ready tensors and the PyTorch Dataset."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from jadnet.config import DataConfig
from jadnet.data.io import Series, StaticFields
from jadnet.data.preprocessing import (
    Normalizer,
    chronological_split,
    context_indices,
    evaluation_hour_mask,
    parse_times,
    regrid_bilinear,
    static_channels,
    time_features,
    to_channels_first,
)


@dataclass
class PreparedSeries:
    """All tensors of one hourly series, aligned on the WRF grid (row 0 = south)."""

    times: pd.DatetimeIndex
    base: torch.Tensor  # (N, 4, H, W) interpolated GFS, physical units
    inputs: torch.Tensor  # (N, 4, H, W) interpolated GFS, standardized
    context: torch.Tensor  # (N, k) indices of the GFS hours used as input
    time_features: torch.Tensor  # (N, 2) [DoY, HoD]
    static: torch.Tensor  # (S, H, W)
    coarse: torch.Tensor | None = None  # (N, 4, 17, 13) full-domain GFS, standardized (row 0 = north)
    targets: torch.Tensor | None = None  # (N, 4, H, W) WRF, physical units
    residual_targets: torch.Tensor | None = None  # (N, 4, H, W) standardized WRF - base
    extra: torch.Tensor | None = None  # (N, E, H, W) extra per-hour input channels (standardized ridge base)

    @property
    def eval_mask(self) -> np.ndarray:
        return evaluation_hour_mask(self.times)

    @property
    def num_input_channels(self) -> int:
        extra = 0 if self.extra is None else self.extra.shape[1]
        return self.inputs.shape[1] * self.context.shape[1] + self.static.shape[0] + extra

    @property
    def num_coarse_channels(self) -> int:
        return 0 if self.coarse is None else self.coarse.shape[1] * self.context.shape[1]


@dataclass
class TrainingData:
    series: PreparedSeries
    train_idx: np.ndarray
    val_idx: np.ndarray  # empty in full-data mode
    normalizer: Normalizer
    base_model: Any = None  # fitted RidgeBase when data.base == "ridge" (needed to build the test series)


def interpolate_gfs(series: Series, static: StaticFields) -> np.ndarray:
    return regrid_bilinear(series.gfs, static.gfs_lats, static.gfs_lons, static.wrf_lats, static.wrf_lons)


def build_series(
    series: Series,
    base: np.ndarray,
    static: StaticFields,
    normalizer: Normalizer,
    cfg: DataConfig,
    target_base: np.ndarray | None = None,
) -> PreparedSeries:
    """`base` = bilinear GFS (network inputs). `target_base` = field the network corrects (default: `base`)."""
    times = parse_times(series.times)
    if cfg.use_static:
        static_ch = static_channels(static.dem, static.wrf_lats, static.wrf_lons, normalizer.dem_mean, normalizer.dem_std)
    else:
        static_ch = np.zeros((0, *static.dem.shape), dtype=np.float32)

    prepared = PreparedSeries(
        times=times,
        base=torch.from_numpy(base),
        inputs=torch.from_numpy(normalizer.normalize_input(base)),
        context=torch.from_numpy(context_indices(times, cfg.context_offsets)),
        time_features=torch.from_numpy(time_features(times)),
        static=torch.from_numpy(static_ch),
    )
    if cfg.use_coarse_gfs:
        prepared.coarse = torch.from_numpy(normalizer.normalize_coarse(to_channels_first(series.gfs)))
    if cfg.terrain_features:
        slope_y, slope_x = np.gradient(static.dem.astype(np.float32) / 1000.0)  # km of height per 3 km pixel
        scale = float(np.sqrt((slope_x**2 + slope_y**2).mean()))
        slope_x, slope_y = slope_x / scale, slope_y / scale
        prepared.static = torch.cat([prepared.static, torch.from_numpy(np.stack([slope_x, slope_y]))])
        upslope = base[:, 2] * slope_x + base[:, 3] * slope_y  # m/s, positive = GFS wind blowing uphill
        prepared.extra = torch.from_numpy((upslope / 2.0)[:, None].astype(np.float32))
    if target_base is not None:
        prepared.base = torch.from_numpy(target_base)
        ridge_channels = torch.from_numpy(normalizer.normalize_input(target_base))
        prepared.extra = ridge_channels if prepared.extra is None else torch.cat([prepared.extra, ridge_channels], dim=1)
    if series.wrf is not None:
        targets = to_channels_first(series.wrf)
        prepared.targets = torch.from_numpy(targets)
        prepared.residual_targets = torch.from_numpy(normalizer.normalize_residual(targets - prepared.base.numpy()))
    return prepared


def prepare_training_data(train: Series, static: StaticFields, cfg: DataConfig, full_data: bool = False) -> TrainingData:
    """Regrid, split chronologically and fit the normalizer on the training partition only.

    full_data=True (final fit): every hour is used for training and there is no validation set.
    """
    base = interpolate_gfs(train, static)
    times = parse_times(train.times)
    keep = np.ones(len(times), dtype=bool)
    if cfg.train_end is not None:
        keep = np.asarray(times < pd.Timestamp(cfg.train_end) + pd.Timedelta(days=1))
    if full_data:
        train_idx, val_idx = np.flatnonzero(keep), np.array([], dtype=np.int64)
    elif cfg.holdout is not None:
        start, end = pd.Timestamp(cfg.holdout[0]), pd.Timestamp(cfg.holdout[1]) + pd.Timedelta(days=1)
        gap = pd.Timedelta(hours=cfg.embargo_hours)
        val_idx = np.flatnonzero(keep & (times >= start) & (times < end))
        train_idx = np.flatnonzero(keep & ((times < start - gap) | (times >= end + gap)))
        if len(train_idx) == 0 or len(val_idx) == 0:
            raise ValueError("Holdout split produced an empty partition")
    else:
        train_idx, val_idx = chronological_split(times[keep], cfg.val_days, cfg.embargo_hours)  # `keep` is a prefix
    targets = to_channels_first(train.wrf[train_idx])
    coarse = to_channels_first(train.gfs[train_idx])
    normalizer = Normalizer.fit(base[train_idx], targets, static.dem, coarse)
    if cfg.base == "ridge":
        from jadnet.ridge import RidgeBase

        base_model, ridge_base = RidgeBase.fit(train, base, train_idx, cfg.ridge_folds)
        residual = targets.astype(np.float64) - ridge_base[train_idx]  # cross-fitted on these hours
        normalizer.residual_mean = residual.mean(axis=(0, 2, 3)).tolist()
        normalizer.residual_std = residual.std(axis=(0, 2, 3)).tolist()
        series = build_series(train, base, static, normalizer, cfg, target_base=ridge_base)
        return TrainingData(series=series, train_idx=train_idx, val_idx=val_idx, normalizer=normalizer, base_model=base_model)
    series = build_series(train, base, static, normalizer, cfg)
    return TrainingData(series=series, train_idx=train_idx, val_idx=val_idx, normalizer=normalizer)


def prepare_test_data(
    test: Series, static: StaticFields, normalizer: Normalizer, cfg: DataConfig, base_model: Any = None
) -> PreparedSeries:
    base = interpolate_gfs(test, static)
    if cfg.base == "ridge":
        if base_model is None:
            raise ValueError("data.base='ridge' needs the RidgeBase fitted on the training data")
        return build_series(test, base, static, normalizer, cfg, target_base=base_model.predict(test, base))
    return build_series(test, base, static, normalizer, cfg)


class DownscalingDataset(Dataset):
    """Sample i -> input stack [IGFS(t+o for o in offsets), static], full-domain GFS, time features, residual target."""

    def __init__(self, series: PreparedSeries, indices: np.ndarray) -> None:
        self.series = series
        self.indices = torch.as_tensor(indices, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> dict[str, torch.Tensor]:
        s = self.series
        idx = self.indices[item]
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
            sample["y"] = s.residual_targets[idx]
        return sample
