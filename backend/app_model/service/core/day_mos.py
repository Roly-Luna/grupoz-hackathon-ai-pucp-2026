"""Day-view MOS: a per-pixel linear correction of the bilinear GFS map driven by the GFS state and its daily statistics.

WRF pixels that share the same enclosing GFS cell form a group with one predictor matrix: the GFS fields on the 4 x 4
cells around the group at the target hour, their daily mean (4 x 4 cells) and their daily range (2 x 2 enclosing
cells). RH and T share one design; U and V share another without moisture inputs. Each target hour has its own
coefficients (an hour-weighted, recency-weighted ridge fitted once on the training period and frozen in the bundle):

    prediction = bilinear GFS + hour mean of the residual + ((predictors - hour mean) * scale) @ coefficients

Hour 00 UTC is not modelled (the WRF run is re-initialised there): those rows come back as NaN.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from service.core.features import make_field, stencil_groups
from service.core.grid import GFS_SHAPE, PIXELS, WRF_SHAPE, StaticGrid, regrid_bilinear
from service.core.timeline import GfsSeries, hour_positions

BUNDLE_FILE = "linear/day_mos.npz"
STENCIL_HALF = 2


@dataclass(frozen=True)
class _Design:
    """One fitted predictor design, shared by a subset of the WRF variables.

    Attributes:
        targets: Indices of the predicted variables (0 RH, 1 T, 2 U, 3 V).
        blocks: (GFS field name, cell set) of every predictor block in column order; the cell set is "s4" (the 4 x 4
            cells around the group) or "s2" (the 2 x 2 enclosing cells).
        mean: Hour mean of the raw predictors, shape (groups, hours, p).
        scale: Multiplier of the centred predictors, shape (groups, p).
        coef: Ridge coefficients, shape (hours, len(targets), p, 2450); the last axis is the flattened WRF map.
    """

    targets: tuple[int, ...]
    blocks: tuple[tuple[str, str], ...]
    mean: np.ndarray
    scale: np.ndarray
    coef: np.ndarray


class DayViewMos:
    """The day-view MOS member of the linear share, rebuilt from its exported coefficients."""

    def __init__(
        self,
        grid: StaticGrid,
        hours: tuple[int, ...],
        designs: tuple[_Design, ...],
        residual_mean: np.ndarray,
        group_of_pixel: np.ndarray,
    ) -> None:
        """Assemble the model and check that its pixel groups match the grid.

        Args:
            grid: The static grid of the domain.
            hours: Hours of the day (UTC) with fitted coefficients, in the order of the hour axis of the arrays.
            designs: The fitted designs; together they cover the four variables once.
            residual_mean: Hour mean of WRF minus bilinear GFS, shape (hours, 4, 2450).
            group_of_pixel: Stencil group of every WRF pixel at fit time, shape (2450,).

        Raises:
            ValueError: If the stencil groups of the grid differ from the ones used at fit time.
        """
        self._grid = grid
        self._hours = hours
        self._designs = designs
        self._residual_mean = residual_mean
        self._groups = stencil_groups(grid, STENCIL_HALF)
        current = np.empty(PIXELS, dtype=int)
        for index, (pixels, _, _) in enumerate(self._groups):
            current[pixels] = index
        if not np.array_equal(current, group_of_pixel):
            raise ValueError("The stencil groups of the grid differ from the exported day-view MOS")

    @classmethod
    def load(cls, bundle_dir: Path, grid: StaticGrid) -> DayViewMos:
        """Read the exported model from ``<bundle_dir>/linear/day_mos.npz``.

        Args:
            bundle_dir: Root folder of the model bundle.
            grid: The static grid of the domain.

        Returns:
            The ready-to-use model.
        """
        with np.load(bundle_dir / BUNDLE_FILE, allow_pickle=False) as data:
            meta = json.loads(str(data["meta"]))
            designs = tuple(
                _Design(
                    targets=tuple(spec["targets"]),
                    blocks=tuple((name, cells) for name, cells in spec["blocks"]),
                    mean=data[f"{spec['name']}_mean"],
                    scale=data[f"{spec['name']}_scale"],
                    coef=data[f"{spec['name']}_coef"],
                )
                for spec in meta["designs"]
            )
            return cls(grid, tuple(meta["hours"]), designs, data["residual_mean"], data["group_of_pixel"])

    def predict(self, series: GfsSeries, rows: np.ndarray) -> np.ndarray:
        """Predict the WRF-like maps at some frames of a GFS series.

        The daily statistics use every frame of the series that falls on the same UTC day, so the series should hold
        the whole days of the requested frames.

        Args:
            series: The hourly GFS series sent by the client.
            rows: Frame indices to predict.

        Returns:
            Maps of shape (len(rows), 4, 70, 35), float32, RH clipped to 0-100; NaN at 00 UTC rows.

        Raises:
            ValueError: If a requested hour other than 00 UTC has no fitted coefficients.
        """
        rows = np.asarray(rows, dtype=int)
        hours = series.hours[rows]
        out = np.full((len(rows), 4, PIXELS), np.nan)
        active = hours > 0
        if active.any():
            out[active] = self._predict_rows(series, rows[active], hour_positions(hours[active], self._hours, "day-view MOS"))
        return out.reshape(len(rows), 4, *WRF_SHAPE).astype(np.float32)

    def _predict_rows(self, series: GfsSeries, rows: np.ndarray, positions: np.ndarray) -> np.ndarray:
        """Predict frames that all have fitted coefficients.

        Args:
            series: The hourly GFS series.
            rows: Frame indices, none at 00 UTC.
            positions: Position of each frame's hour on the hour axis.

        Returns:
            Flattened maps of shape (len(rows), 4, 2450), float64, RH clipped to 0-100.
        """
        base = regrid_bilinear(series.cube[rows], self._grid).reshape(len(rows), 4, PIXELS)
        prediction = self._residual_mean[positions] + base
        names = {name for design in self._designs for name, _ in design.blocks}
        fields = {name: make_field(name, series.cube, series.times)[rows].reshape(len(rows), *GFS_SHAPE) for name in names}
        for design in self._designs:
            prediction[:, list(design.targets)] += self._anomaly(design, fields, positions)
        prediction[:, 0] = np.clip(prediction[:, 0], 0.0, 100.0)
        return prediction

    def _anomaly(self, design: _Design, fields: dict[str, np.ndarray], positions: np.ndarray) -> np.ndarray:
        """Regression part of one design: centred, scaled predictors times the hour's coefficients.

        Args:
            design: The fitted design.
            fields: GFS predictor fields of the requested frames, each of shape (n, 17, 13).
            positions: Position of each frame's hour on the hour axis, shape (n,).

        Returns:
            Array of shape (n, len(design.targets), 2450).
        """
        result = np.zeros((len(positions), len(design.targets), PIXELS))
        targets = np.arange(len(design.targets))
        for group, (pixels, gfs_rows, gfs_cols) in enumerate(self._groups):
            predictors = np.hstack([_cells(fields[name], gfs_rows, gfs_cols, cells) for name, cells in design.blocks])
            for position in np.unique(positions):
                frames = np.flatnonzero(positions == position)
                centred = (predictors[frames] - design.mean[group, position]) * design.scale[group]
                coef = design.coef[position][:, :, pixels].astype(np.float64)
                result[np.ix_(frames, targets, pixels)] = np.einsum("np,tpq->ntq", centred, coef)
        return result


def _cells(field: np.ndarray, gfs_rows: np.ndarray, gfs_cols: np.ndarray, cells: str) -> np.ndarray:
    """Take the GFS cells of one stencil group from a field.

    Args:
        field: GFS field, shape (n, 17, 13).
        gfs_rows: The 4 GFS rows of the group's stencil.
        gfs_cols: The 4 GFS columns of the group's stencil.
        cells: "s4" for the 4 x 4 stencil or "s2" for its 2 x 2 centre (the enclosing cells).

    Returns:
        Array of shape (n, 16) or (n, 4), float64, row-major over the cells.

    Raises:
        ValueError: If the cell set is unknown.
    """
    if cells == "s4":
        block = field[:, gfs_rows][:, :, gfs_cols]
    elif cells == "s2":
        block = field[:, gfs_rows[1:3]][:, :, gfs_cols[1:3]]
    else:
        raise ValueError(f"Unknown cell set {cells!r}")
    return block.reshape(len(field), -1).astype(np.float64)
