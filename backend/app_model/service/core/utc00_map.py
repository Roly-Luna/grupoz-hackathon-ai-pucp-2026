"""The 00 UTC map ("mix8"): per-pixel ridges fitted on the 00 UTC frames only, where the WRF run is re-initialised.

Each variable is the average of several members. A member corrects the bilinear GFS value of one variable at every
pixel with its own linear regression on GFS predictors around the pixel (coefficients frozen in the bundle):

    T, U, V members:  bilinear GFS + ridge
    RH members:       "loge"  log vapour pressure residual, turned back into RH with the averaged T map
                      "logrh" log RH residual

Predictor specs (tuples, evaluated at the 00 UTC frame; time windows follow the timestamps of the series):
    ("st", v, half, off)    GFS variable v on the (2 half)^2 cells around the pixel at hour offset off
    ("le", half, off)       log vapour pressure on those cells
    ("lrh", half, off)      log RH on those cells
    ("bil", v, off)         bilinear GFS variable v at the pixel
    ("f", name, half, off)  derived GFS field (``features.make_field``) on those cells
    ("lagm", v, half, n)    mean of GFS variable v over the previous n hours, on those cells
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from service.core.features import make_field, stencil_cells
from service.core.grid import GFS_SHAPE, StaticGrid, regrid_bilinear
from service.core.timeline import GfsSeries, absolute_hours

BUNDLE_FILE = "linear/utc00_mix8.npz"
VARIABLE_INDEX: dict[str, int] = {"rh": 0, "t": 1, "u": 2, "v": 3}

FeatureSpec = tuple[str | int, ...]


def saturation_vapour_pressure(temperature: np.ndarray) -> np.ndarray:
    """Saturation vapour pressure over water (Magnus formula used by the 00 UTC map).

    Args:
        temperature: Air temperature in kelvin.

    Returns:
        Saturation vapour pressure in hPa, same shape.
    """
    celsius = temperature - 273.15
    return 6.112 * np.exp(17.67 * celsius / (celsius + 243.5))


def window_rows(series: GfsSeries, rows: np.ndarray, start: int, stop: int) -> list[np.ndarray]:
    """Frames at hours t + start .. t + stop that exist in the series, for every requested frame t.

    When none of those hours exists, the same number of frames immediately before (window in the past) or after
    (window in the future) frame t in the series is used instead, and the frame itself when there is none.

    Args:
        series: The hourly GFS series.
        rows: Frame indices of the requested frames.
        start: First hour offset of the window.
        stop: Last hour offset of the window (inclusive).

    Returns:
        One integer array of frame indices per requested frame.
    """
    hours = absolute_hours(series.times)
    position = {hour: index for index, hour in enumerate(hours)}
    width = stop - start + 1
    windows = []
    for row in rows:
        found = [position[hours[row] + k] for k in range(start, stop + 1) if hours[row] + k in position]
        if not found:
            found = list(range(max(row - width, 0), row)) if stop < 0 else list(range(row + 1, min(row + 1 + width, len(hours))))
        windows.append(np.array(found or [row]))
    return windows


@dataclass(frozen=True)
class _PixelRidge:
    """One member: a per-pixel ridge with intercept on standardised predictors.

    Attributes:
        target: Predicted variable ("rh", "t", "u" or "v").
        features: Predictor specs in column order.
        mode: RH residual type ("loge" or "logrh"); None for T, U and V.
        mean_x: Predictor means, shape (p, 70, 35).
        scale_x: Predictor standard deviations, shape (p, 70, 35).
        coef: Coefficients of the standardised predictors, shape (p, 70, 35).
        mean_y: Target mean (the intercept), shape (70, 35).
    """

    target: str
    features: tuple[FeatureSpec, ...]
    mode: str | None
    mean_x: np.ndarray
    scale_x: np.ndarray
    coef: np.ndarray
    mean_y: np.ndarray

    def apply(self, design: np.ndarray) -> np.ndarray:
        """Evaluate the regression.

        Args:
            design: Predictors, shape (n, p, 70, 35).

        Returns:
            Predicted residual, shape (n, 70, 35).
        """
        return self.mean_y + np.einsum("nphw,phw->nhw", (design - self.mean_x) / self.scale_x, self.coef)


class _Predictors:
    """Lazily built, cached predictor fields at the requested 00 UTC frames of a series."""

    def __init__(self, series: GfsSeries, rows: np.ndarray, grid: StaticGrid) -> None:
        """Prepare the builder.

        Args:
            series: The hourly GFS series.
            rows: Frame indices of the 00 UTC frames to predict.
            grid: The static grid of the domain.
        """
        self._series = series
        self._rows = rows
        self._grid = grid
        self._cache: dict[FeatureSpec, np.ndarray] = {}
        self.bilinear = self._bilinear_at(rows)

    def design(self, specs: tuple[FeatureSpec, ...]) -> np.ndarray:
        """Stack the predictors of several specs.

        Args:
            specs: Predictor specs.

        Returns:
            Array of shape (n, p, 70, 35), float64.
        """
        return np.concatenate([self._feature(spec) for spec in specs], 1)

    def _feature(self, spec: FeatureSpec) -> np.ndarray:
        """Build (or fetch from the cache) the predictors of one spec.

        Args:
            spec: Predictor spec; its first item names the kind.

        Returns:
            Array of shape (n, k, 70, 35), float64.

        Raises:
            KeyError: If the kind is unknown.
        """
        if spec not in self._cache:
            builders = {"st": self._gfs_cells, "le": self._log_vapour_cells, "lrh": self._log_rh_cells,
                        "bil": self._bilinear_variable, "f": self._field_cells, "lagm": self._lag_mean_cells}
            self._cache[spec] = builders[str(spec[0])](*spec[1:])
        return self._cache[spec]

    def _at(self, offset: int) -> np.ndarray:
        """Frame index of hour t + offset for every requested frame (window rule of :func:`window_rows`).

        Args:
            offset: Hour offset.

        Returns:
            Integer array of frame indices.
        """
        if offset == 0:
            return self._rows
        windows = window_rows(self._series, self._rows, offset, offset)
        return np.array([rows[-1] if offset < 0 else rows[0] for rows in windows])

    def _bilinear_at(self, rows: np.ndarray) -> np.ndarray:
        """Bilinear GFS fields at some frames.

        Args:
            rows: Frame indices.

        Returns:
            Array of shape (len(rows), 4, 70, 35), float64.
        """
        return regrid_bilinear(self._series.cube[rows], self._grid).astype(np.float64)

    def _cells(self, cube: np.ndarray, variable: int, half: int) -> np.ndarray:
        """Stencil cells of a GFS-grid cube.

        Args:
            cube: GFS-grid fields, shape (n, 17, 13, c).
            variable: Channel to take.
            half: Half-width of the stencil.

        Returns:
            Array of shape (n, (2 half)^2, 70, 35), float64.
        """
        return stencil_cells(cube, self._grid, variable, half).astype(np.float64)

    def _gfs_cells(self, variable: int, half: int, offset: int) -> np.ndarray:
        """GFS variable on the stencil cells at an hour offset.

        Args:
            variable: GFS channel (0 RH, 1 T, 2 U, 3 V).
            half: Half-width of the stencil.
            offset: Hour offset.

        Returns:
            Array of shape (n, (2 half)^2, 70, 35).
        """
        return self._cells(self._series.cube[self._at(offset)], variable, half)

    def _log_vapour_cells(self, half: int, offset: int) -> np.ndarray:
        """Log vapour pressure on the stencil cells at an hour offset.

        Args:
            half: Half-width of the stencil.
            offset: Hour offset.

        Returns:
            Array of shape (n, (2 half)^2, 70, 35).
        """
        cube = self._series.cube[self._at(offset)]
        rh, temperature = self._cells(cube, 0, half), self._cells(cube, 1, half)
        return np.log(np.maximum(rh, 1.0) * saturation_vapour_pressure(temperature) / 100)

    def _log_rh_cells(self, half: int, offset: int) -> np.ndarray:
        """Log RH on the stencil cells at an hour offset.

        Args:
            half: Half-width of the stencil.
            offset: Hour offset.

        Returns:
            Array of shape (n, (2 half)^2, 70, 35).
        """
        return np.log(np.maximum(self._cells(self._series.cube[self._at(offset)], 0, half), 1.0))

    def _bilinear_variable(self, variable: int, offset: int) -> np.ndarray:
        """Bilinear GFS variable at the pixel at an hour offset.

        Args:
            variable: GFS channel.
            offset: Hour offset.

        Returns:
            Array of shape (n, 1, 70, 35).
        """
        fields = self.bilinear if offset == 0 else self._bilinear_at(self._at(offset))
        return fields[:, variable:variable + 1]

    def _field_cells(self, name: str, half: int, offset: int) -> np.ndarray:
        """Derived GFS field on the stencil cells at an hour offset.

        Args:
            name: Field name understood by ``features.make_field``.
            half: Half-width of the stencil.
            offset: Hour offset.

        Returns:
            Array of shape (n, (2 half)^2, 70, 35).
        """
        field = make_field(name, self._series.cube, self._series.times).reshape(len(self._series), *GFS_SHAPE, 1)
        return self._cells(field[self._at(offset)], 0, half)

    def _lag_mean_cells(self, variable: int, half: int, hours: int) -> np.ndarray:
        """Mean of a GFS variable over the previous hours, on the stencil cells.

        Args:
            variable: GFS channel.
            half: Half-width of the stencil.
            hours: Length of the window (hours t - hours .. t - 1).

        Returns:
            Array of shape (n, (2 half)^2, 70, 35).
        """
        cube = self._series.cube
        means = np.stack([cube[rows, ..., variable].astype(np.float64).mean(0)
                          for rows in window_rows(self._series, self._rows, -hours, -1)])
        return self._cells(means[..., None], 0, half)


class Utc00Map:
    """The mix8 00 UTC map, rebuilt from its exported per-pixel ridges."""

    def __init__(self, grid: StaticGrid, members: tuple[_PixelRidge, ...]) -> None:
        """Assemble the model.

        Args:
            grid: The static grid of the domain.
            members: The fitted members; every variable has at least one.

        Raises:
            ValueError: If a variable has no member.
        """
        self._grid = grid
        self._members = {name: tuple(m for m in members if m.target == name) for name in VARIABLE_INDEX}
        empty = [name for name, group in self._members.items() if not group]
        if empty:
            raise ValueError(f"The 00 UTC map has no member for {empty}")

    @classmethod
    def load(cls, bundle_dir: Path, grid: StaticGrid) -> Utc00Map:
        """Read the exported model from ``<bundle_dir>/linear/utc00_mix8.npz``.

        Args:
            bundle_dir: Root folder of the model bundle.
            grid: The static grid of the domain.

        Returns:
            The ready-to-use model.
        """
        with np.load(bundle_dir / BUNDLE_FILE, allow_pickle=False) as data:
            meta = json.loads(str(data["meta"]))
            members = tuple(
                _PixelRidge(
                    target=spec["target"],
                    features=tuple(tuple(feature) for feature in spec["features"]),
                    mode=spec["mode"],
                    mean_x=data[f"member{index}_mean_x"],
                    scale_x=data[f"member{index}_scale_x"],
                    coef=data[f"member{index}_coef"],
                    mean_y=data[f"member{index}_mean_y"],
                )
                for index, spec in enumerate(meta["members"])
            )
        return cls(grid, members)

    def predict(self, series: GfsSeries, rows: np.ndarray) -> np.ndarray:
        """Predict the WRF-like maps at 00 UTC frames of a GFS series.

        The predictors use the previous 12 hours and the next hour of each frame, so the series should hold them.

        Args:
            series: The hourly GFS series sent by the client.
            rows: Frame indices, all at 00 UTC.

        Returns:
            Maps of shape (len(rows), 4, 70, 35), float32, RH clipped to 0-100.

        Raises:
            ValueError: If a requested frame is not at 00 UTC.
        """
        rows = np.asarray(rows, dtype=int)
        if (series.hours[rows] != 0).any():
            raise ValueError("The 00 UTC map only predicts 00 UTC frames")
        predictors = _Predictors(series, rows, self._grid)
        wind_and_t = {name: self._average(name, predictors) for name in ("t", "u", "v")}
        rh = np.mean([_rh_member(member, predictors, wind_and_t["t"]) for member in self._members["rh"]], 0)
        return np.stack([rh, wind_and_t["t"], wind_and_t["u"], wind_and_t["v"]], 1).astype(np.float32)

    def _average(self, name: str, predictors: _Predictors) -> np.ndarray:
        """Average of the members of T, U or V.

        Args:
            name: Variable name ("t", "u" or "v").
            predictors: Predictor builder of the requested frames.

        Returns:
            Array of shape (n, 70, 35), float64.
        """
        base = predictors.bilinear[:, VARIABLE_INDEX[name]]
        return np.mean([base + member.apply(predictors.design(member.features)) for member in self._members[name]], 0)


def _rh_member(member: _PixelRidge, predictors: _Predictors, temperature: np.ndarray) -> np.ndarray:
    """RH prediction of one member.

    Args:
        member: An RH member.
        predictors: Predictor builder of the requested frames.
        temperature: The averaged T map of the same frames (K), used to turn vapour pressure back into RH.

    Returns:
        RH in %, clipped to 0-100, shape (n, 70, 35).

    Raises:
        ValueError: If the member's mode is unknown.
    """
    base = predictors.bilinear
    residual = member.apply(predictors.design(member.features))
    if member.mode == "loge":
        vapour = np.maximum(base[:, 0], 1.0) * saturation_vapour_pressure(base[:, 1]) / 100
        return (100 * vapour * np.exp(residual) / saturation_vapour_pressure(temperature)).clip(0, 100)
    if member.mode == "logrh":
        return np.exp(np.log(np.maximum(base[:, 0], 1.0)) + residual).clip(0, 100)
    raise ValueError(f"Unknown RH mode {member.mode!r}")
