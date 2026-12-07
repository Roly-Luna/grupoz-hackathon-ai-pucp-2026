"""Local per-pixel MOS: the six model-output-statistics regressions of the linear share (m3a, m4all, m4e, m3d, m4dir, m4l5).

WRF pixels that share the same enclosing GFS cell form a stencil group with one predictor vector per frame: the four
GFS variables and five derived fields on the 4 x 4 cells around the group at several hour offsets, plus rectified
wind directions on the 2 x 2 enclosing cells. Predictors are centred per hour of the day and standardized with
constants frozen at fit time; every pixel and target hour has its own coefficients:

    prediction = bilinear GFS + hour mean of the residual + ((predictors - hour mean) / sd * scale) @ coefficients

The members only differ in which predictors and penalties they use, and all of them see the same standardized
predictor for the same input, so their T, U and V coefficients are averaged exactly into one set. RH keeps one set per
distinct member (each member is clipped to 0-100 before the mean). Only the Kaggle-scored hours 03-21 UTC are fitted;
00 UTC rows come back as NaN.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from service.core.features import make_field, stencil_groups
from service.core.grid import GFS_SHAPE, PIXELS, WRF_SHAPE, StaticGrid, regrid_bilinear
from service.core.timeline import GfsSeries, hour_positions, neighbour_rows

BUNDLE_FILE = "linear/mos.npz"
STENCIL_HALF = 2
GFS_VARIABLES = 4


@dataclass(frozen=True)
class RhMember:
    """RH coefficients of one distinct MOS member.

    Attributes:
        weight: Share of the member in the RH mean (members with identical RH coefficients are merged).
        coef: Coefficients, shape (hours, p, 2450), float32; they use the first p predictor columns.
    """

    weight: float
    coef: np.ndarray


def derived_fields(cube: np.ndarray, times: pd.DatetimeIndex, names: Sequence[str]) -> np.ndarray:
    """Derived GFS fields used as extra stencil predictors.

    Args:
        cube: GFS fields, shape (n, 17, 13, 4).
        times: Valid times of the frames.
        names: Field names understood by ``features.make_field``.

    Returns:
        Array of shape (n, 17, 13, len(names)), float64.
    """
    return np.stack([make_field(name, cube, times).reshape(len(cube), *GFS_SHAPE) for name in names], -1)


def direction_features(cube: np.ndarray, gfs_rows: np.ndarray, gfs_cols: np.ndarray, frames: np.ndarray,
                       directions: int) -> np.ndarray:
    """Wind projected on evenly spaced directions and rectified, on the 2 x 2 GFS cells that enclose a group.

    Args:
        cube: GFS fields, shape (n, 17, 13, 4).
        gfs_rows: The 4 GFS rows of the group's stencil (the middle two enclose the group).
        gfs_cols: The 4 GFS columns of the group's stencil.
        frames: Frames to describe.
        directions: Number of directions (angles k * 360 / directions degrees from east, counter-clockwise).

    Returns:
        Array of shape (len(frames), 4 * directions), float64, ordered by (cell, direction).
    """
    cells = cube[frames][:, gfs_rows[1:3]][:, :, gfs_cols[1:3]].reshape(len(frames), -1, GFS_VARIABLES).astype(np.float64)
    angles = np.arange(directions) * 2 * np.pi / directions
    projected = cells[:, :, 2, None] * np.cos(angles) + cells[:, :, 3, None] * np.sin(angles)
    return np.maximum(projected, 0).reshape(len(frames), -1)


def group_features(cube: np.ndarray, derived: np.ndarray, gfs_rows: np.ndarray, gfs_cols: np.ndarray, frames: np.ndarray,
                   neighbours: Sequence[np.ndarray], directions: int) -> np.ndarray:
    """Raw predictors of one stencil group, in the column layout shared by all members.

    Per hour offset: the 4 x 4 cells of RH, T, U, V (cell-major, variable-minor), then the 4 x 4 cells of the derived
    fields (cell-major, field-minor); after all offsets, the rectified wind directions.

    Args:
        cube: GFS fields, shape (n, 17, 13, 4).
        derived: Derived fields, shape (n, 17, 13, k).
        gfs_rows: The 4 GFS rows of the group's stencil.
        gfs_cols: The 4 GFS columns of the group's stencil.
        frames: Frames to describe.
        neighbours: For every hour offset, the frame read for each of ``frames``.
        directions: Number of wind directions.

    Returns:
        Array of shape (len(frames), len(neighbours) * 16 * (4 + k) + 4 * directions), float64.
    """
    n = len(cube)
    cells = np.hstack([cube[:, gfs_rows][:, :, gfs_cols].reshape(n, -1).astype(np.float64),
                       derived[:, gfs_rows][:, :, gfs_cols].reshape(n, -1)])
    blocks = [cells[rows] for rows in neighbours]
    return np.hstack([*blocks, direction_features(cube, gfs_rows, gfs_cols, frames, directions)])


class MosEnsemble:
    """Mean of the six local MOS members (RH clipped per member), rebuilt from the exported coefficients."""

    def __init__(
        self,
        grid: StaticGrid,
        offsets: tuple[int, ...],
        fields: tuple[str, ...],
        directions: int,
        hours: tuple[int, ...],
        feature_mean: np.ndarray,
        feature_sd: np.ndarray,
        feature_scale: np.ndarray,
        residual_mean: np.ndarray,
        coef_wind_temperature: np.ndarray,
        rh_members: tuple[RhMember, ...],
        group_of_pixel: np.ndarray,
    ) -> None:
        """Assemble the model and check that its pixel groups match the grid.

        Args:
            grid: The static grid of the domain.
            offsets: Hour offsets of the predictor blocks, in column order.
            fields: Derived GFS fields of every block.
            directions: Number of rectified wind directions.
            hours: Hours of the day (UTC) with fitted coefficients, in the order of the hour axis of the arrays.
            feature_mean: Hour mean of the raw predictors, shape (groups, hours, P).
            feature_sd: Standard deviation of the centred predictors, shape (groups, P).
            feature_scale: Weight of every standardized predictor, shape (P,).
            residual_mean: Hour mean of WRF minus bilinear GFS, shape (hours, 4, 2450).
            coef_wind_temperature: Member-averaged coefficients of T, U and V, shape (hours, 3, P, 2450), float32.
            rh_members: RH coefficients of the distinct members; their weights add up to 1.
            group_of_pixel: Stencil group of every WRF pixel at fit time, shape (2450,).

        Raises:
            ValueError: If the stencil groups of the grid differ from the ones used at fit time.
        """
        self._grid = grid
        self._offsets = offsets
        self._fields = fields
        self._directions = directions
        self._hours = hours
        self._feature_mean = feature_mean
        self._feature_sd = feature_sd
        self._feature_scale = feature_scale
        self._residual_mean = residual_mean
        self._coef_wind_temperature = coef_wind_temperature
        self._rh_members = rh_members
        self._groups = stencil_groups(grid, STENCIL_HALF)
        current = np.empty(PIXELS, dtype=int)
        for index, (pixels, _, _) in enumerate(self._groups):
            current[pixels] = index
        if not np.array_equal(current, group_of_pixel):
            raise ValueError("The stencil groups of the grid differ from the exported MOS")

    @classmethod
    def load(cls, bundle_dir: Path, grid: StaticGrid) -> MosEnsemble:
        """Read the exported model from ``<bundle_dir>/linear/mos.npz``.

        Args:
            bundle_dir: Root folder of the model bundle.
            grid: The static grid of the domain.

        Returns:
            The ready-to-use model.
        """
        with np.load(bundle_dir / BUNDLE_FILE, allow_pickle=False) as data:
            meta = json.loads(str(data["meta"]))
            rh_members = tuple(RhMember(member["weight"], data[f"coef_rh_{index}"])
                               for index, member in enumerate(meta["rh_members"]))
            return cls(grid, tuple(meta["offsets"]), tuple(meta["fields"]), meta["directions"], tuple(meta["hours"]),
                       data["feature_mean"], data["feature_sd"], data["feature_scale"], data["residual_mean"],
                       data["coef_wind_temperature"], rh_members, data["group_of_pixel"])

    def predict(self, series: GfsSeries, rows: np.ndarray) -> np.ndarray:
        """Predict the WRF-like maps at some frames of a GFS series.

        Neighbouring hours (up to 6 h before and after) are read from the series; missing ones fall back to the
        closest available hour, as in training.

        Args:
            series: The hourly GFS series sent by the client.
            rows: Frame indices to predict.

        Returns:
            Maps of shape (len(rows), 4, 70, 35), float32, RH clipped to 0-100 per member; NaN at 00 UTC rows
            (the MOS does not model the initial frame of the WRF run).

        Raises:
            ValueError: If a requested hour other than 00 UTC has no fitted coefficients.
        """
        rows = np.asarray(rows, dtype=int)
        hours = series.hours[rows]
        active = hours > 0
        prediction = np.full((len(rows), 4, PIXELS), np.nan, np.float32)
        if active.any():
            prediction[active] = self._predict_rows(series, rows[active], hour_positions(hours[active], self._hours, "MOS"))
        return prediction.reshape(len(rows), 4, *WRF_SHAPE)

    def _predict_rows(self, series: GfsSeries, rows: np.ndarray, positions: np.ndarray) -> np.ndarray:
        """Predict frames that all have fitted coefficients.

        Args:
            series: The hourly GFS series.
            rows: Frame indices, none at 00 UTC.
            positions: Position of each frame's hour on the hour axis.

        Returns:
            Flattened maps of shape (len(rows), 4, 2450), float64.
        """
        base = regrid_bilinear(series.cube[rows], self._grid).reshape(len(rows), 4, PIXELS).astype(np.float64)
        prediction = base + self._residual_mean[positions]
        rh = np.zeros((len(rows), PIXELS))
        derived = derived_fields(series.cube, series.times, self._fields)
        neighbours = [neighbour_rows(series.times, offset)[rows] for offset in self._offsets]
        for group, (pixels, gfs_rows, gfs_cols) in enumerate(self._groups):
            raw = group_features(series.cube, derived, gfs_rows, gfs_cols, rows, neighbours, self._directions)
            for position in np.unique(positions):
                frames = np.flatnonzero(positions == position)
                standardized = (raw[frames] - self._feature_mean[group, position]) / self._feature_sd[group]
                standardized *= self._feature_scale
                coef = self._coef_wind_temperature[position][:, :, pixels].astype(np.float64)
                prediction[np.ix_(frames, [1, 2, 3], pixels)] += np.einsum("np,vpq->nvq", standardized, coef)
                rh[np.ix_(frames, pixels)] = self._rh_mean(prediction[np.ix_(frames, [0], pixels)][:, 0],
                                                           standardized, position, pixels)
        prediction[:, 0] = rh
        return prediction

    def _rh_mean(self, offset: np.ndarray, standardized: np.ndarray, position: int, pixels: np.ndarray) -> np.ndarray:
        """Weighted mean of the RH members, each clipped to 0-100, for frames of one hour and one stencil group.

        Args:
            offset: Bilinear GFS RH plus the residual hour mean, shape (frames, pixels).
            standardized: Standardized predictors of the frames, shape (frames, P).
            position: Position of the frames' hour on the hour axis.
            pixels: Flat indices of the group's pixels.

        Returns:
            Array of shape (frames, pixels), float64.
        """
        total = np.zeros_like(offset)
        for member in self._rh_members:
            coef = member.coef[position][:, pixels].astype(np.float64)
            total += member.weight * np.clip(offset + standardized[:, :coef.shape[0]] @ coef, 0.0, 100.0)
        return total
