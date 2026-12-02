"""Export the serving bundle of `submissions/final_blend_6unet_ridge.csv` into app_modelo/artifacts.

The U-Net checkpoints are downloaded from the Modal volume beforehand (checkpoints/<member>.pt).
This script refits the full-data ridge (closed form, same settings as run `ridge_pc32_p2_a3_tau45_full`),
saves its parameters, and writes the blend manifest.

    PYTHONPATH=. .venv/bin/python scripts/export_model_bundle.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from jadnet.config import ExperimentConfig
from jadnet.data.io import load_static, load_train
from jadnet.data.preprocessing import EVALUATION_HOURS, parse_times, regrid_bilinear, to_channels_first
from jadnet.ridge import RidgeConfig, _Features, _fit_params

DATA_DIR = Path("data")
ARTIFACTS = Path("app_modelo/artifacts")

MANIFEST = {
    "name": "jadnet-blend-6unet-ridge",
    "version": "2026.11.26",
    "description": "0.6 * mean of 6 U-Net members + 0.4 * per-hour ridge; at 00 UTC every member uses the anchor.",
    "unet_weight": 0.6,
    "ridge_weight": 0.4,
    "anchor_member": "v3full",
    # Each member maps every variable to the checkpoint that predicts it.
    "members": [
        {"RH": "v3full", "T": "v3full", "U": "v3full", "V": "v3full"},
        {"RH": "v2full", "T": "v2full", "U": "v2full", "V": "v2full"},
        {"RH": "v3nodoyfull", "T": "v3nodoyfull", "U": "v3nodoyfull", "V": "v3nodoyfull"},
        {"RH": "v3s7full", "T": "v3s7full", "U": "v3s7full", "V": "v3s7full"},
        {"RH": "xthermofull", "T": "xthermofull", "U": "xwindfull", "V": "xwindfull"},
        {"RH": "xterrfull", "T": "xterrfull", "U": "xterrfull", "V": "xterrfull"},
    ],
    "ridge": "ridge_full.npz",
    "static": "data/static.npz",
    "gfs": "data/test.npz",
}


def export_ridge(cfg: RidgeConfig) -> None:
    data_cfg = ExperimentConfig().data
    static, train = load_static(DATA_DIR, data_cfg), load_train(DATA_DIR, data_cfg)
    times = parse_times(train.times)
    base = regrid_bilinear(train.gfs, static.gfs_lats, static.gfs_lons, static.wrf_lats, static.wrf_lons)
    residual = (to_channels_first(train.wrf) - base).reshape(len(times), -1)
    features = _Features(train.gfs, cfg)
    feat = features(train)
    hours = times.hour.to_numpy()
    age = np.asarray((times.max() - times) / pd.Timedelta(days=1), dtype=np.float64)
    weights = np.exp(-age / cfg.recency_tau_days)

    params = []
    for hour in EVALUATION_HOURS:
        pool = [hour] if hour == 0 else [h for h in range(hour - cfg.hour_pool, hour + cfg.hour_pool + 1) if 1 <= h <= 23]
        fit = np.flatnonzero(np.isin(hours, pool))
        params.append(_fit_params(feat[fit], residual[fit], weights[fit], cfg.alpha))
    mean, std, coef, bias = (np.stack(p) for p in zip(*params, strict=True))
    np.savez(
        ARTIFACTS / MANIFEST["ridge"],
        hours=np.asarray(EVALUATION_HOURS, dtype=np.int64),
        offsets=np.asarray(cfg.offsets, dtype=np.int64),
        use_initial_state=np.asarray(cfg.use_initial_state),
        gfs_mean=features.mean, gfs_std=features.std, pca_center=features.center, pca_components=features.components,
        feature_mean=mean, feature_std=std, coef=coef, bias=bias,
    )


def main() -> None:
    missing = {m for member in MANIFEST["members"] for m in member.values() if not (ARTIFACTS / "checkpoints" / f"{m}.pt").exists()}
    if missing:
        raise SystemExit(f"Missing checkpoints: {sorted(missing)}")
    export_ridge(RidgeConfig(full_data=True))
    (ARTIFACTS / "manifest.json").write_text(json.dumps(MANIFEST, indent=2) + "\n")
    print("bundle written to", ARTIFACTS)


if __name__ == "__main__":
    main()
