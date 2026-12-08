from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.data.preprocessing import parse_times

GFS_SHAPE: tuple[int, int] = (17, 13)
WRF_SHAPE: tuple[int, int] = (70, 35)
PIXELS: int = WRF_SHAPE[0] * WRF_SHAPE[1]
VARIABLES: tuple[str, ...] = ("RH", "T", "U", "V")
# Kaggle-scored hours of the day (UTC).
EVAL_HOURS: tuple[int, ...] = (0, 3, 6, 9, 12, 15, 18, 21)
# Per-variable error scale of the competition metric (RH %, T K, U m/s, V m/s).
DEN: np.ndarray = np.array([25.360, 2.0652, 2.6776, 2.0876])
DAY_ZERO = pd.Timestamp("2024-01-01")
EPOCH = pd.Timestamp("1970-01-01")
# The 7 forward validation cuts (jadnet/kridge.py FORWARD_SETS): name -> (last training day or None, first and last
# validated day). "event" is held out with a 1-day embargo and trained on both sides.
FORWARD_SETS: dict[str, tuple[str | None, str, str]] = {
    "near": ("2024-06-15", "2024-06-17", "2024-06-30"),
    "far": ("2024-05-14", "2024-06-01", "2024-06-30"),
    "event": (None, "2024-06-01", "2024-06-08"),
    "w0420": ("2024-04-20", "2024-04-22", "2024-05-25"),
    "w0505": ("2024-05-05", "2024-05-07", "2024-06-09"),
    "w0518": ("2024-05-17", "2024-05-19", "2024-06-21"),
    "w0527": ("2024-05-26", "2024-05-28", "2024-06-30"),
}

ShiftFn = Callable[[int], np.ndarray]


def day_numbers(
    times: pd.DatetimeIndex,
) -> np.ndarray:
    """Day index (days since 2024-01-01) of every valid time.

    Args:
        times: Valid times.

    Returns:
        Integer array of shape (n,).
    """
    return ((times.normalize() - DAY_ZERO) // pd.Timedelta(days=1)).to_numpy()


def day_of(
    date: str,
) -> int:
    """Day index of a calendar date.

    Args:
        date: Date such as ``"2024-06-30"``.

    Returns:
        Days since 2024-01-01.
    """
    return (pd.Timestamp(date) - DAY_ZERO).days


def first_rows(
    day_index: np.ndarray,
) -> np.ndarray:
    """Row of the first frame of each frame's UTC day.

    Args:
        day_index: Day index of every frame, shape (n,).

    Returns:
        Integer array of shape (n,).
    """
    return pd.Series(np.arange(len(day_index))).groupby(day_index).transform("min").to_numpy()


def make_shift(
    times: pd.DatetimeIndex,
) -> ShiftFn:
    """Build the hour-offset lookup of the training code (``jadnet.mos._shift_fn``).

    For an offset o, frame t reads hour t + o; when that hour is missing, the closest existing hour between t + o and t
    is used (falling back to t itself).

    Args:
        times: Valid times of the timeline (strictly increasing, gaps allowed).

    Returns:
        A function offset -> integer array of shape (n,) with the row read by every frame (results are cached).
    """
    n = len(times)
    absolute = ((times - EPOCH) // pd.Timedelta(hours=1)).to_numpy()
    position = {h: i for i, h in enumerate(absolute)}
    cache: dict[int, np.ndarray] = {}

    def shift(
        offset: int,
    ) -> np.ndarray:
        """Rows read at one hour offset.

        Args:
            offset: Hour offset (negative = earlier).

        Returns:
            Integer array of shape (n,).
        """
        if offset == 0:
            return np.arange(n)
        if offset not in cache:
            step = -1 if offset > 0 else 1
            cache[offset] = np.array(
                [next(position[h + k] for k in range(offset, step, step) if h + k in position) for h in absolute]
            )
        return cache[offset]

    return shift


def hour_centre(
    features: np.ndarray,
    hour: np.ndarray,
    fit_rows: np.ndarray,
    weights: np.ndarray,
    hours: Iterable[int] = range(1, 24),
) -> dict[int, np.ndarray]:
    """Subtract, in place, the recency-weighted mean of each hour of the day computed on the fit rows.

    Port of ``jadnet.mos._hour_centre``: every row of hour h (fit or not) loses the mean of the fit rows of hour h.

    Args:
        features: Array of shape (n, p); modified in place.
        hour: Hour of the day of every row, shape (n,).
        fit_rows: Rows used for the means.
        weights: Recency weight of every row, shape (n,).
        hours: Hours of the day to centre.

    Returns:
        Mapping hour -> mean vector of shape (p,).
    """
    means = {}
    for h in hours:
        rows = fit_rows[hour[fit_rows] == h]
        mean = (weights[rows, None] * features[rows]).sum(0) / weights[rows].sum()
        means[h] = mean
        features[hour == h] -= mean
    return means


def make_field(
    name: str,
    cube: np.ndarray,
    day_index: np.ndarray,
) -> np.ndarray:
    """Raw predictor field derived from the GFS cube (``jadnet.kridge.make_field``, the names used by v10b).

    Args:
        name: ``rh``, ``t``, ``u``, ``v``, ``spd`` (wind speed), ``uu`` (U|U|), ``div`` (divergence), or an operator
            applied to another name: ``gx:`` (west-east gradient), ``gy:`` (south-north gradient), ``dmean:`` and
            ``drange:`` (mean and max-min over the frames of the same UTC day).
        cube: GFS fields, shape (n, 17, 13, 4).
        day_index: Day index of every frame, shape (n,) (only the daily statistics use it).

    Returns:
        Array of shape (n, 221), float64; column = GFS row * 13 + GFS column.

    Raises:
        KeyError: If the name is not one of the supported fields.
    """
    n = len(cube)
    if ":" in name:
        operator, rest = name.split(":", 1)
        if operator in ("gx", "gy"):
            field = make_field(rest, cube, day_index).reshape(n, *GFS_SHAPE)
            gradient = np.gradient(field, axis=2) if operator == "gx" else -np.gradient(field, axis=1)
            return gradient.reshape(n, -1)
        if operator in ("dmean", "drange"):
            grouped = pd.DataFrame(make_field(rest, cube, day_index)).groupby(day_index)
            if operator == "dmean":
                return grouped.transform("mean").to_numpy()
            return grouped.transform("max").to_numpy() - grouped.transform("min").to_numpy()
        raise KeyError(name)
    rh, temperature, u, v = (cube[..., i].astype(np.float64) for i in range(4))
    if name == "rh":
        field = rh
    elif name == "t":
        field = temperature
    elif name == "u":
        field = u
    elif name == "v":
        field = v
    elif name == "spd":
        field = np.sqrt(u * u + v * v)
    elif name == "uu":
        field = u * np.abs(u)
    elif name == "div":
        field = np.gradient(u, axis=2) - np.gradient(v, axis=1)  # du/dx + dv/dy, y = north = -row
    else:
        raise KeyError(name)
    return field.reshape(n, -1)


def enclosing_cells(
    static: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """GFS cell (north-west corner) that encloses every WRF row and column.

    Args:
        static: Static grid fields (``gfs_lats``, ``gfs_lons``, ``wrf_lats``, ``wrf_lons``).

    Returns:
        GFS row of every WRF row (70,) and GFS column of every WRF column (35,).
    """
    gfs_lats, gfs_lons = static["gfs_lats"].astype(float), static["gfs_lons"].astype(float)
    row_of = np.clip(
        np.floor((gfs_lats[0] - static["wrf_lats"].astype(float)) / 0.25).astype(int), 0, len(gfs_lats) - 2
    )
    col_of = np.clip(
        np.floor((static["wrf_lons"].astype(float) - gfs_lons[0]) / 0.25).astype(int), 0, len(gfs_lons) - 2
    )
    return row_of, col_of


def stencil_cells(
    cube: np.ndarray,
    static: dict[str, np.ndarray],
    variable: int,
    half: int,
) -> np.ndarray:
    """One GFS variable at the (2 half) x (2 half) coarse cells around every WRF pixel (``jadnet.kridge._stencil``).

    Args:
        cube: GFS fields, shape (n, 17, 13, c).
        static: Static grid fields.
        variable: Channel of ``cube`` to read.
        half: Half width of the stencil (1 -> 2 x 2 cells, 2 -> 4 x 4 cells); edge cells are repeated.

    Returns:
        Array of shape (n, (2 half)^2, 70, 35).
    """
    row_of, col_of = enclosing_cells(static)
    offsets = np.arange(-(half - 1), half + 1)
    return np.stack(
        [
            cube[:, np.clip(row_of + dr, 0, cube.shape[1] - 1)][:, :, np.clip(col_of + dc, 0, cube.shape[2] - 1)][
                ..., variable
            ]
            for dr in offsets
            for dc in offsets
        ],
        1,
    )


def stencil_groups(
    static: dict[str, np.ndarray],
    half: int,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Group the WRF pixels by enclosing GFS cell (``jadnet.mos.stencil_groups``).

    Args:
        static: Static grid fields.
        half: Half width of the stencil.

    Returns:
        One tuple per group: flat pixel indices (row * 35 + column), GFS rows and GFS columns of the stencil.
    """
    gfs_lats, gfs_lons = static["gfs_lats"], static["gfs_lons"]
    row_of, col_of = enclosing_cells(static)
    offsets = np.arange(-(half - 1), half + 1)
    groups = []
    for row in np.unique(row_of):
        for col in np.unique(col_of):
            pixels = np.flatnonzero(((row_of == row)[:, None] & (col_of == col)[None, :]).ravel())
            if len(pixels):
                groups.append(
                    (pixels, np.clip(row + offsets, 0, len(gfs_lats) - 1), np.clip(col + offsets, 0, len(gfs_lons) - 1))
                )
    return groups


def skill(
    prediction: np.ndarray,
    truth: np.ndarray,
) -> float:
    """Competition skill 1 - mean over variables of RMSE / DEN.

    Args:
        prediction: Maps, shape (n, 4, 70, 35).
        truth: Maps of the same shape.

    Returns:
        The skill (higher is better).
    """
    ratios = np.sqrt(((prediction.astype(np.float64) - truth) ** 2).mean((0, 2, 3))) / DEN
    return float(1 - ratios.mean())


@dataclass(frozen=True)
class Timeline:
    """Training and test frames joined in one timeline, as in the "test" mode of the original linear code.

    Attributes:
        cube: GFS fields of every frame, shape (M, 17, 13, 4), float32.
        times: Valid times, length M, strictly increasing.
        truth: WRF fields, shape (M, 70, 35, 4); zero on the test rows.
        fit: True on the training rows used in the fit.
        pred_idx: Rows of the scored test frames (hours in ``EVAL_HOURS``).
        test_times: Valid times of the scored test frames as ``YYYYMMDDHH`` strings.
        n_train: Number of training rows (the first rows of the timeline).
    """

    cube: np.ndarray
    times: pd.DatetimeIndex
    truth: np.ndarray
    fit: np.ndarray
    pred_idx: np.ndarray
    test_times: np.ndarray
    n_train: int


def join_timeline(
    train_cube: np.ndarray,
    train_times: np.ndarray,
    train_truth: np.ndarray,
    test_cube: np.ndarray,
    test_times: np.ndarray,
    smoke_days: int | None = None,
) -> Timeline:
    """Join the training and test sets exactly like ``python -m jadnet.kridge test`` and ``jadnet.mos`` test mode.

    Args:
        train_cube: Training GFS, shape (N, 17, 13, 4).
        train_times: Training times as ``YYYYMMDDHH`` strings, shape (N,).
        train_truth: Training WRF, shape (N, 70, 35, 4).
        test_cube: Test GFS, shape (T, 17, 13, 4).
        test_times: Test times as ``YYYYMMDDHH`` strings, shape (T,).
        smoke_days: If set, fit only on the last ``smoke_days`` training days (smoke tests); None = every row.

    Returns:
        The joined timeline.

    Raises:
        ValueError: If the joined times are not increasing.
    """
    times_train, times_test = parse_times(train_times), parse_times(test_times)
    n_train = len(times_train)
    cube = np.concatenate([train_cube, test_cube])
    times = times_train.append(times_test)
    if not times.is_monotonic_increasing:
        raise ValueError("The test times must come after the training times (joined timeline not increasing)")
    truth = np.concatenate([train_truth, np.zeros((len(times_test),) + train_truth.shape[1:], train_truth.dtype)])
    fit = np.arange(len(times)) < n_train
    if smoke_days is not None:
        days = day_numbers(times)
        fit &= days > days[fit].max() - smoke_days
    pred_idx = n_train + np.flatnonzero(np.isin(times_test.hour.to_numpy(), EVAL_HOURS))
    return Timeline(cube, times, truth, fit, pred_idx, np.asarray(test_times)[pred_idx - n_train], n_train)


def forward_cut(
    name: str,
    day_index: np.ndarray,
    scored: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Rows, fit mask and recency anchor of one forward validation cut (``jadnet.kridge`` main, validate mode).

    Args:
        name: Key of ``FORWARD_SETS``.
        day_index: Day index of every training frame.
        scored: True on the training frames at a scored hour.

    Returns:
        Validated rows, fit mask and the day used as ``train_end``.
    """
    end, lo, hi = FORWARD_SETS[name]
    rows = np.flatnonzero((day_index >= day_of(lo)) & (day_index <= day_of(hi)) & scored)
    fit = (day_index <= day_of(end)) if end else ((day_index < day_of(lo) - 1) | (day_index > day_of(hi) + 1))
    return rows, fit, (day_of(end) if end else day_of(hi) + 12)


def es_bolton(
    temperature: np.ndarray,
) -> np.ndarray:
    """Saturation vapour pressure (Bolton formula), as the 00 UTC stencil maps of the original code.

    Args:
        temperature: Air temperature in K.

    Returns:
        Saturation vapour pressure in hPa.
    """
    return 6.112 * np.exp(17.67 * (temperature - 273.15) / (temperature - 273.15 + 243.5))


def pixel_ridge(
    design: np.ndarray,
    target: np.ndarray,
    design_pred: np.ndarray,
    weights: np.ndarray,
    ridge: float,
) -> np.ndarray:
    """Per-pixel weighted ridge with intercept on standardized predictors (``jadnet.kridge._pixel_ridge``).

    The same algebra is used by the 00 UTC stencil map of the kernel ridge and by every member of the mix8 map
    (``analysis/v10/utc00/lib2.pixel_ridge``).

    Args:
        design: Fit predictors, shape (n, p, 70, 35).
        target: Fit target, shape (n, 70, 35).
        design_pred: Predictors of the rows to predict, shape (m, p, 70, 35).
        weights: Row weights, shape (n,) or (n, 70, 35); normalized per pixel.
        ridge: Penalty on the standardized coefficients.

    Returns:
        Prediction, shape (m, 70, 35), float64.
    """
    p = design.shape[1]
    w = np.broadcast_to(weights if np.ndim(weights) == 3 else np.asarray(weights)[:, None, None], target.shape).astype(
        float
    )
    w = w / w.sum(0)
    mean_x = np.einsum("nhw,nphw->phw", w, design)
    mean_y = (w * target).sum(0)
    scale_x = np.sqrt(np.einsum("nhw,nphw->phw", w, (design - mean_x) ** 2)) + 1e-9
    z = ((design - mean_x) / scale_x).transpose(0, 2, 3, 1)
    wz = z * w[..., None]
    gram = np.einsum("nhwp,nhwq->hwpq", wz, z)
    rhs = np.einsum("nhwp,nhw->hwp", wz, target - mean_y)
    coef = np.linalg.solve(gram + ridge * np.eye(p), rhs[..., None])[..., 0]
    return mean_y + np.einsum("mhwp,hwp->mhw", ((design_pred - mean_x) / scale_x).transpose(0, 2, 3, 1), coef)
