"""Per-hour ridge downscaler: GFS principal components -> per-pixel residual WRF - bilinear(GFS).

One closed-form linear model per evaluated UTC hour (trained on the neighbouring hours of the same WRF run),
with recency weights exp(-age/tau). Settings were chosen under FORWARD evaluation (analysis/07_ridge_tune.py).
It is far less flexible than the U-Net, and extrapolates better when the target period is weeks away from the
training data (analysis/06_ridge_vs_unet.py). The run directory has the same layout as a JADNet run.
"""

from __future__ import annotations

import json
import logging
import time
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from pydantic import BaseModel, Field

from jadnet import VARIABLES
from jadnet.config import ExperimentConfig, RuntimeSettings
from jadnet.data.io import Series, load_static, load_test, load_train
from jadnet.data.preprocessing import (
    EVALUATION_HOURS, chronological_split, context_indices, evaluation_hour_mask, parse_times, regrid_bilinear, to_channels_first,
)
from jadnet.evaluation.metrics import evaluate
from jadnet.evaluation.submission import write_submission
from jadnet.evaluation.visualize import hourly_rmse_figure, spatial_rmse_figure
from jadnet.reproducibility import collect_environment
from jadnet.tracking import MLflowTracker, flatten

logger = logging.getLogger(__name__)


class RidgeConfig(BaseModel):
    name: str = "ridge"
    n_components: int = Field(32, ge=1)  # GFS principal components (full 17x13 domain, 4 variables)
    offsets: list[int] = Field(default_factory=lambda: [-6, -4, -2, -1, 0, 1, 2, 4, 6])  # GFS hours relative to t
    use_initial_state: bool = True  # GFS at the first hour of the day (WRF is re-initialized at 00 UTC)
    hour_pool: int = Field(2, ge=0)  # train hour h with hours h-pool..h+pool of the same run
    alpha: float = Field(3.0, gt=0)  # ridge penalty per training sample (standardized features)
    recency_tau_days: float | None = Field(45.0, gt=0)
    val_days: int = 14
    embargo_hours: int = 24
    full_data: bool = False
    clip_rh: bool = True


class _Features:
    """GFS standardization + PCA fitted on the training hours only; applied to any series."""

    def __init__(self, gfs: np.ndarray, cfg: RidgeConfig) -> None:
        flat = gfs.reshape(len(gfs), -1, gfs.shape[-1]).astype(np.float64)
        self.mean, self.std = flat.mean((0, 1)), flat.std((0, 1))
        z = self._standardize(gfs)
        self.center = z.mean(0)
        self.components = np.linalg.svd(z - self.center, full_matrices=False)[2][: cfg.n_components]
        self.cfg = cfg

    def _standardize(self, gfs: np.ndarray) -> np.ndarray:
        return ((gfs.astype(np.float64) - self.mean) / self.std).reshape(len(gfs), -1)

    def __call__(self, series: Series) -> np.ndarray:
        times = parse_times(series.times)
        pcs = (self._standardize(series.gfs) - self.center) @ self.components.T
        context = context_indices(times, self.cfg.offsets)
        blocks = [pcs[context[:, j]] for j in range(context.shape[1])]
        if self.cfg.use_initial_state:
            day = times.normalize()
            first = pd.Series(np.arange(len(times))).groupby(day.values).transform("min").to_numpy()
            blocks.append(pcs[first])
        return np.hstack(blocks)


def _fit_params(feat: np.ndarray, target: np.ndarray, weights: np.ndarray, alpha: float) -> tuple[np.ndarray, ...]:
    w = weights * len(weights) / weights.sum()
    mean = (w[:, None] * feat).sum(0) / w.sum()
    std = np.sqrt((w[:, None] * (feat - mean) ** 2).sum(0) / w.sum()) + 1e-6
    bias = (w[:, None] * target).sum(0) / w.sum()
    u, s, vt = np.linalg.svd((feat - mean) / std * np.sqrt(w)[:, None], full_matrices=False)
    coef = vt.T @ ((s / (s**2 + alpha * len(feat)))[:, None] * (u.T @ ((target - bias) * np.sqrt(w)[:, None])))
    return mean, std, coef.astype(np.float32), bias.astype(np.float32)


def _fit_predict(feat: np.ndarray, target: np.ndarray, weights: np.ndarray, queries: list[np.ndarray], alpha: float) -> list[np.ndarray]:
    mean, std, coef, bias = _fit_params(feat, target, weights, alpha)
    return [((q - mean) / std) @ coef + bias for q in queries]


class RidgeBase:
    """Per-hour ridge for ALL 24 hours, used as the field a network corrects (data.base='ridge')."""

    def __init__(self, features: _Features, models: dict[int, tuple[np.ndarray, ...]]) -> None:
        self.features, self.models = features, models

    @staticmethod
    def _pool(hour: int, width: int) -> list[int]:
        return [hour] if hour == 0 else [h for h in range(hour - width, hour + width + 1) if 1 <= h <= 23]

    @classmethod
    def fit(cls, train: Series, bilinear: np.ndarray, train_idx: np.ndarray, folds: int, cfg: RidgeConfig | None = None) -> tuple[RidgeBase, np.ndarray]:
        """Returns (model fitted on `train_idx`, base (N, 4, H, W)).

        Base of a training hour = prediction of a ridge that did not see its block of days (+-1 day embargo);
        base of any other hour (validation) = prediction of the model fitted on all of `train_idx`.
        """
        cfg = cfg or RidgeConfig()
        times = parse_times(train.times)
        hours = times.hour.to_numpy()
        day = np.asarray((times.normalize() - times.min().normalize()) / pd.Timedelta(days=1)).astype(int)
        residual = (to_channels_first(train.wrf) - bilinear).reshape(len(times), -1)
        features = _Features(train.gfs[train_idx], cfg)
        feat = features(train)
        age = np.asarray((times[train_idx].max() - times) / pd.Timedelta(days=1), dtype=np.float64)
        weights = np.exp(-np.abs(age) / cfg.recency_tau_days) if cfg.recency_tau_days else np.ones(len(times))
        in_train = np.zeros(len(times), dtype=bool)
        in_train[train_idx] = True
        train_days = np.unique(day[train_idx])
        fold_of_day = dict(zip(train_days.tolist(), (np.arange(len(train_days)) * folds // len(train_days)).tolist(), strict=True))
        fold = np.array([fold_of_day.get(d, -1) for d in day.tolist()])
        out = np.zeros_like(residual, dtype=np.float32)
        models: dict[int, tuple[np.ndarray, ...]] = {}
        for hour in range(24):
            fit = np.flatnonzero(in_train & np.isin(hours, cls._pool(hour, cfg.hour_pool)))
            mean, std, coef, bias = models[hour] = _fit_params(feat[fit], residual[fit], weights[fit], cfg.alpha)
            other = np.flatnonzero(~in_train & (hours == hour))
            out[other] = ((feat[other] - mean) / std) @ coef + bias
            for k in range(folds):
                held = np.flatnonzero(in_train & (hours == hour) & (fold == k))
                if not len(held):
                    continue
                lo, hi = day[in_train & (fold == k)].min(), day[in_train & (fold == k)].max()
                keep = fit[(day[fit] < lo - 1) | (day[fit] > hi + 1)]
                (out[held],) = _fit_predict(feat[keep], residual[keep], weights[keep], [feat[held]], cfg.alpha)
        return cls(features, models), out.reshape(bilinear.shape) + bilinear

    def predict(self, series: Series, bilinear: np.ndarray) -> np.ndarray:
        feat = self.features(series)
        hours = parse_times(series.times).hour.to_numpy()
        out = np.zeros((len(hours), bilinear[0].size), dtype=np.float32)
        for hour, (mean, std, coef, bias) in self.models.items():
            sel = hours == hour
            out[sel] = ((feat[sel] - mean) / std) @ coef + bias
        return out.reshape(bilinear.shape) + bilinear


def run_ridge(cfg: RidgeConfig, settings: RuntimeSettings) -> dict[str, Any]:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s", force=True)
    base_cfg = ExperimentConfig()
    t0 = time.perf_counter()
    started = datetime.now(UTC)
    tau = f"{cfg.recency_tau_days:g}" if cfg.recency_tau_days else "none"
    run_name = f"{cfg.name}_pc{cfg.n_components}_p{cfg.hour_pool}_a{cfg.alpha:g}_tau{tau}{'_full' if cfg.full_data else ''}_{started:%Y%m%d-%H%M%S}"
    run_dir = settings.artifacts_dir / "runs" / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    static = load_static(settings.data_dir, base_cfg.data)
    train, test = load_train(settings.data_dir, base_cfg.data), load_test(settings.data_dir, base_cfg.data)
    times = parse_times(train.times)
    if cfg.full_data:
        train_idx, val_idx = np.arange(len(times)), np.array([], dtype=np.int64)
    else:
        train_idx, val_idx = chronological_split(times, cfg.val_days, cfg.embargo_hours)
    val_eval = val_idx[evaluation_hour_mask(times[val_idx])] if len(val_idx) else val_idx
    test_times = parse_times(test.times)
    test_eval = np.flatnonzero(evaluation_hour_mask(test_times))

    grid = (static.gfs_lats, static.gfs_lons, static.wrf_lats, static.wrf_lons)
    base, base_test = regrid_bilinear(train.gfs, *grid), regrid_bilinear(test.gfs, *grid)
    wrf = to_channels_first(train.wrf)
    shape = wrf.shape[1:]
    residual = (wrf - base).reshape(len(times), -1)
    features = _Features(train.gfs[train_idx], cfg)
    feat, feat_test = features(train), features(test)
    hours, hours_test = times.hour.to_numpy(), test_times.hour.to_numpy()
    age = np.asarray((times[train_idx].max() - times) / pd.Timedelta(days=1), dtype=np.float64)
    weights = np.exp(-age / cfg.recency_tau_days) if cfg.recency_tau_days else np.ones(len(times))
    in_train = np.zeros(len(times), dtype=bool)
    in_train[train_idx] = True

    val_pred = np.empty((len(val_eval), residual.shape[1]), dtype=np.float32)
    test_pred = np.empty((len(test_eval), residual.shape[1]), dtype=np.float32)
    for hour in EVALUATION_HOURS:
        pool = [hour] if hour == 0 else [h for h in range(hour - cfg.hour_pool, hour + cfg.hour_pool + 1) if 1 <= h <= 23]
        fit = np.flatnonzero(in_train & np.isin(hours, pool))
        v, s = hours[val_eval] == hour, hours_test[test_eval] == hour
        out_val, out_test = _fit_predict(feat[fit], residual[fit], weights[fit], [feat[val_eval[v]], feat_test[test_eval[s]]], cfg.alpha)
        val_pred[v], test_pred[s] = out_val, out_test

    def physical(res: np.ndarray, base_fields: np.ndarray) -> np.ndarray:
        pred = res.reshape(len(res), *shape) + base_fields
        if cfg.clip_rh:
            pred[:, 0] = pred[:, 0].clip(0.0, 100.0)
        return pred.astype(np.float32)

    test_fields = physical(test_pred, base_test[test_eval])
    predictions: dict[str, np.ndarray] = {"test": test_fields, "test_times": test.times[test_eval]}
    final: dict[str, float] = {}
    tracker = MLflowTracker(settings.tracking_uri, base_cfg.tracking.experiment_name, settings.artifacts_dir / "mlartifacts")
    (run_dir / "config_resolved.yaml").write_text(yaml.safe_dump(cfg.model_dump(mode="json"), sort_keys=False))
    (run_dir / "environment.json").write_text(json.dumps(collect_environment(), indent=2))
    description = "Per-hour ridge on GFS principal components (recency-weighted); predicts the residual WRF - bilinear GFS"
    tags = {"model": "ridge", "mode": "full_data" if cfg.full_data else "validation"}
    with tracker.start_run(run_name, tags, description, False) as run_id:
        tracker.log_params(flatten(cfg.model_dump(mode="json")) | {"n_train": len(train_idx), "n_val_eval_hours": len(val_eval), "n_features": feat.shape[1]})
        tracker.log_artifact(run_dir / "config_resolved.yaml")
        tracker.log_artifact(run_dir / "environment.json")
        if len(val_eval):
            val_fields = physical(val_pred, base[val_eval])
            target = torch.from_numpy(wrf[val_eval])
            final = {f"final/{k}": v for k, v in evaluate(torch.from_numpy(val_fields), target).items()}
            bilinear = evaluate(torch.from_numpy(base[val_eval]), target)
            final["baseline_bilinear/skill_score"] = bilinear["skill_score"]
            predictions |= {"val": val_fields, "val_idx": val_eval}
            vh = hours[val_eval]
            ratios = {
                name: np.asarray([[evaluate(torch.from_numpy(p[vh == h]), target[vh == h])[f"ratio_{v}"] for v in VARIABLES] for h in EVALUATION_HOURS])
                for name, p in (("ridge", val_fields), ("bilinear GFS", base[val_eval]))
            }
            tracker.log_figure(hourly_rmse_figure(np.asarray(EVALUATION_HOURS), ratios), "figures/val_error_by_hour.png")
            rmse_maps = np.sqrt(((val_fields - wrf[val_eval]) ** 2).mean(0))
            tracker.log_figure(spatial_rmse_figure(rmse_maps, static.dem, f"{run_name} · validation RMSE per pixel"), "figures/val_rmse_maps.png")
            # No epochs in a closed-form fit: one line in the trainer's format so the log monitor records it.
            logger.info("epoch   1 | loss %.4f | val loss %.4f skill %.4f | closed-form fit, %d training hours",
                        1 - final["final/skill_score"], 1 - final["final/skill_score"], final["final/skill_score"], len(train_idx))
        else:
            logger.info("Full-data fit on %d hours: no validation (see the validation run with the same settings)", len(train_idx))
        submission_path = run_dir / "submission.csv"
        write_submission(test_fields, test.times[test_eval], settings.data_dir / base_cfg.data.sample_submission_file, submission_path)
        np.savez_compressed(run_dir / "predictions.npz", **predictions)
        final["duration_min"] = (time.perf_counter() - t0) / 60
        tracker.log_metrics(final)
        tracker.log_artifact(submission_path, "submission")
        summary = {
            "run_name": run_name, "mlflow_run_id": run_id, "run_dir": str(run_dir), "mode": tags["mode"],
            "train_period": f"{times[train_idx[0]]} -> {times[train_idx[-1]]}",
            "val_period": f"{times[val_idx[0]]} -> {times[val_idx[-1]]}" if len(val_idx) else "none",
            "final": final, "submission": str(submission_path),
        }
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
        tracker.log_artifact(run_dir / "summary.json")
    logger.info("Done: %s", json.dumps(summary, indent=2))
    return summary
