"""Blend of U-Net checkpoints and a per-hour ridge, as described by artifacts/manifest.json.

All GFS inputs (data/test.npz) are prepared once at startup; a request only runs the networks
on the requested hours.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import default_collate

from jadnet import VARIABLES
from jadnet.config import DataConfig, ExperimentConfig
from jadnet.data.dataset import DownscalingDataset, build_series
from jadnet.data.io import Series, StaticFields, load_series, load_static
from jadnet.data.preprocessing import (
    EVALUATION_HOURS,
    Normalizer,
    context_indices,
    evaluation_hour_mask,
    parse_times,
    regrid_bilinear,
)
from jadnet.evaluation.predict import ResidualDecoder, forward_batch
from jadnet.models.jadnet import build_model
from jadnet.training.checkpoint import load_checkpoint

DEVICE = torch.device("cpu")
RH = VARIABLES.index("RH")


class UNetMember:
    """One self-contained checkpoint (weights + config + normalizer) with its prepared input series."""

    def __init__(self, checkpoint: Path, gfs: Series, static: StaticFields, bilinear: np.ndarray) -> None:
        state = load_checkpoint(checkpoint, map_location=DEVICE)
        cfg = ExperimentConfig.model_validate(state["config"])
        if cfg.data.base != "bilinear":
            raise ValueError(f"{checkpoint.name}: only bilinear-base checkpoints can be served")
        normalizer = Normalizer.from_dict(state["normalizer"])
        self.series = build_series(gfs, bilinear, static, normalizer, cfg.data)
        if self.series.num_input_channels != state["in_channels"]:
            raise ValueError(f"{checkpoint.name}: input channels do not match the checkpoint")
        self.model = build_model(state["in_channels"], len(VARIABLES), cfg.model, state.get("coarse_channels", 0))
        self.model.load_state_dict(state["model"])
        self.model.eval()
        self.decoder = ResidualDecoder(normalizer, DEVICE, cfg.inference.clip_rh)

    @torch.no_grad()
    def predict(self, indices: np.ndarray) -> np.ndarray:
        """(N, 4, H, W) physical units for the series hours `indices`."""
        dataset = DownscalingDataset(self.series, indices)
        batch = default_collate([dataset[i] for i in range(len(dataset))])
        output = forward_batch(self.model, batch, DEVICE, amp=False)
        return self.decoder(output, self.series.base[batch["index"]]).numpy()


class RidgeModel:
    """Per-hour ridge on GFS principal components -> residual over bilinear GFS."""

    def __init__(self, path: Path, gfs: Series) -> None:
        with np.load(path) as z:
            params = {k: z[k] for k in z.files}
        self.hour_slot = {int(h): i for i, h in enumerate(params["hours"])}
        self.feature_mean, self.feature_std = params["feature_mean"], params["feature_std"]
        self.coef, self.bias = params["coef"], params["bias"]
        self.features = self._features(gfs, params)

    @staticmethod
    def _features(gfs: Series, p: dict[str, np.ndarray]) -> np.ndarray:
        times = parse_times(gfs.times)
        z = ((gfs.gfs.astype(np.float64) - p["gfs_mean"]) / p["gfs_std"]).reshape(len(times), -1)
        pcs = (z - p["pca_center"]) @ p["pca_components"].T
        context = context_indices(times, p["offsets"].tolist())
        blocks = [pcs[context[:, j]] for j in range(context.shape[1])]
        if bool(p["use_initial_state"]):
            first = pd.Series(np.arange(len(times))).groupby(times.normalize().values).transform("min").to_numpy()
            blocks.append(pcs[first])
        return np.hstack(blocks)

    def predict_residual(self, indices: np.ndarray, hours: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
        out = np.empty((len(indices), int(np.prod(shape))), dtype=np.float32)
        for row, (index, hour) in enumerate(zip(indices, hours, strict=True)):
            slot = self.hour_slot[int(hour)]
            feat = (self.features[index] - self.feature_mean[slot]) / self.feature_std[slot]
            out[row] = feat @ self.coef[slot] + self.bias[slot]
        return out.reshape(len(indices), *shape)


class BlendPredictor:
    """0.6 * mean(U-Net members) + 0.4 * ridge, with the anchor member at 00 UTC (RH clipped to [0, 100])."""

    def __init__(self, artifacts_dir: Path) -> None:
        self.manifest = json.loads((artifacts_dir / "manifest.json").read_text())
        static_path = artifacts_dir / self.manifest["static"]
        static = load_static(static_path.parent, DataConfig(static_file=static_path.name))
        self.static = static
        gfs = load_series(artifacts_dir / self.manifest["gfs"], with_target=False)
        self.times = parse_times(gfs.times)
        self.bilinear = regrid_bilinear(gfs.gfs, static.gfs_lats, static.gfs_lons, static.wrf_lats, static.wrf_lons)
        self.grid_shape: tuple[int, int] = self.bilinear.shape[-2:]
        self._position = {t: i for i, t in enumerate(self.times)}
        self.available_times = self.times[evaluation_hour_mask(self.times)]

        names = sorted({name for member in self.manifest["members"] for name in member.values()})
        self.unets = {name: UNetMember(artifacts_dir / "checkpoints" / f"{name}.pt", gfs, static, self.bilinear) for name in names}
        self.ridge = RidgeModel(artifacts_dir / self.manifest["ridge"], gfs)

    @property
    def name(self) -> str:
        return self.manifest["name"]

    @property
    def version(self) -> str:
        return self.manifest["version"]

    @property
    def evaluation_hours(self) -> tuple[int, ...]:
        return EVALUATION_HOURS

    def is_available(self, time: pd.Timestamp) -> bool:
        return time in self._position and time.hour in EVALUATION_HOURS

    def predict(self, times: list[pd.Timestamp]) -> np.ndarray:
        """(T, 4, H, W) physical units [RH, T, U, V] for naive-UTC `times` (all must be available)."""
        indices = np.array([self._position[t] for t in times], dtype=np.int64)
        hours = self.times[indices].hour.to_numpy()
        outputs = {name: unet.predict(indices) for name, unet in self.unets.items()}

        at_00 = hours == 0
        anchor = outputs[self.manifest["anchor_member"]]
        members = []
        for member in self.manifest["members"]:
            fields = np.stack([outputs[member[v]][:, k] for k, v in enumerate(VARIABLES)], axis=1)
            fields[at_00] = anchor[at_00]
            members.append(fields)

        ridge = self.ridge.predict_residual(indices, hours, self.bilinear.shape[1:]) + self.bilinear[indices]
        ridge[:, RH] = ridge[:, RH].clip(0.0, 100.0)
        blend = self.manifest["unet_weight"] * np.mean(members, axis=0) + self.manifest["ridge_weight"] * ridge
        blend[:, RH] = blend[:, RH].clip(0.0, 100.0)
        return blend.astype(np.float32)
