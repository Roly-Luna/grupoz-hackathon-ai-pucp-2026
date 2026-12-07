"""Hour-smooth kernel ridge on GFS principal components: the three kernel ridges of the linear share (v3pt3h/q/e).

Each predictor field (RH, T, U, V and five derived fields) is cut to the GFS cells over the WRF domain and projected on
its training principal components. The scores at several hour offsets form feature groups; every group is centred per
hour of the day, scaled and weighted, all with constants frozen at fit time. The model is stored in dual form:

    prediction(b) = bilinear GFS(b) + target hour mean[h_b] + sum_a K(b, a) * coef[a]
    K(b, a)       = <features(b), features(a)> * (share + (1 - share) * exp(-(h_b - h_a)^2 / 2 sigma^2))

where ``a`` runs over the training frames (hours 01-23) whose features are kept in the bundle. RH, T and the two wind
components each use their own kernel (a subset of the feature groups and an hour width). The three versions differ
only in the ridge penalty: their T, U and V coefficients are averaged exactly into one, while RH keeps one coefficient
set per version because each version is clipped to 0-100 before the mean.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from service.core.features import make_field
from service.core.grid import GFS_SHAPE, PIXELS, WRF_SHAPE, StaticGrid, regrid_bilinear
from service.core.timeline import GfsSeries, first_rows, neighbour_rows

BUNDLE_FILE = "linear/kernel_ridge.npz"
FIRST_OF_DAY = "first"

Offset = int | str


@dataclass(frozen=True)
class OffsetGroup:
    """Principal-component scores of one field taken at a set of hour offsets: a contiguous slice of the features.

    Attributes:
        offsets: Hour offsets of the stacked scores; ``"first"`` stands for the first frame of the UTC day.
        start: First feature column of the group.
        stop: End (exclusive) feature column of the group.
    """

    offsets: tuple[Offset, ...]
    start: int
    stop: int


@dataclass(frozen=True)
class PcaBlock:
    """Principal-component projection of one predictor field over the window of GFS cells.

    Attributes:
        field: Field name understood by ``features.make_field``.
        mean: Training mean of every window cell, shape (d,).
        scale: Training standard deviation of the whole field (a scalar, stored as a 0-d array).
        centre: Training mean of the standardized field, shape (d,).
        components: Leading principal axes, shape (k, d).
        groups: Feature groups built from the scores, in column order.
    """

    field: str
    mean: np.ndarray
    scale: np.ndarray
    centre: np.ndarray
    components: np.ndarray
    groups: tuple[OffsetGroup, ...]


@dataclass(frozen=True)
class TargetKernel:
    """The kernel and dual coefficients that serve one or more WRF variables.

    Attributes:
        name: Short name (``"rh"``, ``"t"``, ``"uv"``).
        variables: Served WRF variables (0 RH, 1 T, 2 U, 3 V).
        groups: Indices of the feature groups (numbered in column order over all blocks) that enter the kernel.
        hour_kernel: Hour similarity, shape (24, 24).
        coef: Dual coefficients, shape (members, training frames, len(variables) * 2450), float32; with several
            members the maps are averaged after the RH clip.
    """

    name: str
    variables: tuple[int, ...]
    groups: tuple[int, ...]
    hour_kernel: np.ndarray
    coef: np.ndarray


def hour_kernel(share: float, sigma: float) -> np.ndarray:
    """Similarity between hours of the day used to modulate the feature kernel.

    Args:
        share: Constant part of the similarity (``a`` in training).
        sigma: Width in hours of the Gaussian part.

    Returns:
        Matrix of shape (24, 24): ``share + (1 - share) * exp(-(i - j)^2 / (2 sigma^2))``.
    """
    distance = np.arange(24)[:, None] - np.arange(24)[None, :]
    return share + (1 - share) * np.exp(-0.5 * (distance / sigma) ** 2)


def window_columns(window: tuple[int, int, int, int]) -> np.ndarray:
    """Flat indices (row * 13 + column) of a rectangular window of GFS cells.

    Args:
        window: First row, end row, first column and end column (ends exclusive).

    Returns:
        Integer array of the window cells in row-major order.
    """
    row_start, row_stop, col_start, col_stop = window
    cells = np.arange(GFS_SHAPE[0] * GFS_SHAPE[1]).reshape(GFS_SHAPE)
    return cells[row_start:row_stop, col_start:col_stop].ravel()


def offset_rows(times: pd.DatetimeIndex, offset: Offset) -> np.ndarray:
    """Frame index read for every frame at one hour offset (training rule for missing hours).

    Args:
        times: Valid times of the series.
        offset: Hour offset, or ``"first"`` for the first frame of the UTC day.

    Returns:
        Integer array of shape (n,).
    """
    if offset == FIRST_OF_DAY:
        return first_rows(times)
    return neighbour_rows(times, int(offset))


def stack_offsets(scores: np.ndarray, times: pd.DatetimeIndex, offsets: tuple[Offset, ...], frames: np.ndarray) -> np.ndarray:
    """Concatenate the scores of some frames read at several hour offsets.

    Args:
        scores: Per-frame values, shape (n, k).
        times: Valid times of the series, length n.
        offsets: Hour offsets (or ``"first"``) in column order.
        frames: Frames for which the stacked features are wanted.

    Returns:
        Array of shape (len(frames), k * len(offsets)).
    """
    return np.hstack([scores[offset_rows(times, offset)[frames]] for offset in offsets])


def pca_scores(block: PcaBlock, cube: np.ndarray, times: pd.DatetimeIndex, columns: np.ndarray) -> np.ndarray:
    """Principal-component scores of one predictor field for every frame.

    Args:
        block: The projection of the field.
        cube: GFS fields, shape (n, 17, 13, 4).
        times: Valid times of the frames.
        columns: Window cells kept from the field (see ``window_columns``).

    Returns:
        Scores, shape (n, k), float64.
    """
    field = make_field(block.field, cube, times)[:, columns]
    return ((field - block.mean) / block.scale - block.centre) @ block.components.T


class KernelRidgeEnsemble:
    """Mean of the three kernel ridges (RH clipped per version), rebuilt from the exported dual form."""

    def __init__(
        self,
        grid: StaticGrid,
        window: tuple[int, int, int, int],
        blocks: tuple[PcaBlock, ...],
        feature_hour_mean: np.ndarray,
        feature_scale: np.ndarray,
        train_features: np.ndarray,
        train_hours: np.ndarray,
        target_hour_mean: np.ndarray,
        kernels: tuple[TargetKernel, ...],
    ) -> None:
        """Assemble the model.

        Args:
            grid: The static grid of the domain.
            window: GFS cell window of the predictor fields (first row, end row, first column, end column).
            blocks: PCA projections of the predictor fields, in feature-column order.
            feature_hour_mean: Training mean of every feature per hour of the day, shape (24, D).
            feature_scale: Multiplier of every centred feature, shape (D,).
            train_features: Centred, scaled features of the training frames, shape (A, D), float32.
            train_hours: Hour of the day of every training frame, shape (A,).
            target_hour_mean: Training mean of WRF minus bilinear GFS per hour of the day, shape (24, 4, 2450).
            kernels: The target kernels; together they serve each WRF variable once.

        Raises:
            ValueError: If the kernels do not serve every variable exactly once.
        """
        served = sorted(v for kernel in kernels for v in kernel.variables)
        if served != [0, 1, 2, 3]:
            raise ValueError(f"The kernels must serve RH, T, U and V once, got variables {served}")
        self._grid = grid
        self._columns = window_columns(window)
        self._blocks = blocks
        self._groups = tuple(group for block in blocks for group in block.groups)
        self._feature_hour_mean = feature_hour_mean
        self._feature_scale = feature_scale
        self._train_features = train_features
        self._train_hours = train_hours
        self._target_hour_mean = target_hour_mean
        self._kernels = kernels

    @classmethod
    def load(cls, bundle_dir: Path, grid: StaticGrid) -> KernelRidgeEnsemble:
        """Read the exported model from ``<bundle_dir>/linear/kernel_ridge.npz``.

        Args:
            bundle_dir: Root folder of the model bundle.
            grid: The static grid of the domain.

        Returns:
            The ready-to-use model.
        """
        with np.load(bundle_dir / BUNDLE_FILE, allow_pickle=False) as data:
            meta = json.loads(str(data["meta"]))
            blocks = tuple(
                PcaBlock(
                    field=spec["field"],
                    mean=data[f"pca_mean_{index}"],
                    scale=data[f"pca_scale_{index}"],
                    centre=data[f"pca_centre_{index}"],
                    components=data[f"pca_components_{index}"],
                    groups=tuple(OffsetGroup(tuple(g["offsets"]), g["start"], g["stop"]) for g in spec["groups"]),
                )
                for index, spec in enumerate(meta["blocks"])
            )
            kernels = tuple(
                TargetKernel(
                    name=spec["name"],
                    variables=tuple(spec["variables"]),
                    groups=tuple(spec["groups"]),
                    hour_kernel=hour_kernel(spec["share"], spec["sigma"]),
                    coef=data[f"coef_{spec['name']}"],
                )
                for spec in meta["kernels"]
            )
            return cls(grid, tuple(meta["window"]), blocks, data["feature_hour_mean"], data["feature_scale"],
                       data["train_features"], data["train_hours"], data["target_hour_mean"], kernels)

    def predict(self, series: GfsSeries, rows: np.ndarray) -> np.ndarray:
        """Predict the WRF-like maps at some frames of a GFS series.

        Neighbouring hours (up to 6 h before and after) and the first frame of each UTC day are read from the
        series; missing ones fall back to the closest available hour, as in training.

        Args:
            series: The hourly GFS series sent by the client.
            rows: Frame indices to predict.

        Returns:
            Maps of shape (len(rows), 4, 70, 35), float32, RH clipped to 0-100 per version; NaN at 00 UTC rows
            (the kernel ridges do not model the initial frame of the WRF run).
        """
        rows = np.asarray(rows, dtype=int)
        active = series.hours[rows] > 0
        prediction = np.full((len(rows), 4, PIXELS), np.nan, np.float32)
        if active.any():
            prediction[active] = self._predict_rows(series, rows[active])
        return prediction.reshape(len(rows), 4, *WRF_SHAPE)

    def _predict_rows(self, series: GfsSeries, rows: np.ndarray) -> np.ndarray:
        """Predict frames between 01 and 23 UTC.

        Args:
            series: The hourly GFS series.
            rows: Frame indices, none at 00 UTC.

        Returns:
            Flattened maps of shape (len(rows), 4, 2450), float32.
        """
        hours = series.hours[rows]
        features = self.features(series, rows)
        base = regrid_bilinear(series.cube[rows], self._grid).reshape(len(rows), 4, PIXELS)
        prediction = np.zeros((len(rows), 4, PIXELS), np.float32)
        for kernel in self._kernels:
            variables = list(kernel.variables)
            gram = self._gram(features, kernel.groups) * kernel.hour_kernel[hours][:, self._train_hours].astype(np.float32)
            offset = base[:, variables] + self._target_hour_mean[hours][:, variables]
            for coef in kernel.coef:
                maps = (gram @ coef).reshape(len(rows), len(variables), PIXELS) + offset
                if variables[0] == 0:
                    maps[:, 0] = np.clip(maps[:, 0], 0.0, 100.0)
                prediction[:, variables] += maps / len(kernel.coef)
        return prediction

    def features(self, series: GfsSeries, rows: np.ndarray) -> np.ndarray:
        """Centred, scaled kernel features of some frames, comparable with the stored training features.

        Args:
            series: The hourly GFS series.
            rows: Frame indices, none at 00 UTC.

        Returns:
            Array of shape (len(rows), D), float32.
        """
        hours = series.hours[rows]
        parts = []
        for block in self._blocks:
            scores = pca_scores(block, series.cube, series.times, self._columns)
            for group in block.groups:
                stacked = stack_offsets(scores, series.times, group.offsets, rows)
                parts.append(stacked - self._feature_hour_mean[hours, group.start:group.stop])
        return (np.hstack(parts) * self._feature_scale).astype(np.float32)

    def _gram(self, features: np.ndarray, groups: tuple[int, ...]) -> np.ndarray:
        """Feature kernel between some frames and the training frames over a subset of feature groups.

        Args:
            features: Features of the frames, shape (n, D), float32.
            groups: Indices of the feature groups that enter the kernel.

        Returns:
            Array of shape (n, A), float32.
        """
        gram = np.zeros((len(features), len(self._train_hours)), np.float32)
        for index in groups:
            group = self._groups[index]
            gram += features[:, group.start:group.stop] @ self._train_features[:, group.start:group.stop].T
        return gram
