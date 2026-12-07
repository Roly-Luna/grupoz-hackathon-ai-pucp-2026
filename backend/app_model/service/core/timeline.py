"""An hourly GFS series sent by the client and the rules that pick neighbouring hours from it."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from service.core.grid import GFS_SHAPE

EPOCH = pd.Timestamp("1970-01-01")
DAY_ZERO = pd.Timestamp("2024-01-01")


@dataclass(frozen=True)
class GfsSeries:
    """Raw GFS forecast fields, one frame per hour, exactly as the model saw them in training.

    Attributes:
        times: Valid time of every frame (UTC, timezone-naive), strictly increasing, whole hours; gaps are allowed.
        cube: GFS fields, shape (n, 17, 13, 4), float32: RH (%), T (K), U and V (m/s); row 0 north, column 0 west
            (the layout of ``X`` in ``train.npz``).
    """

    times: pd.DatetimeIndex
    cube: np.ndarray

    def __post_init__(self) -> None:
        """Check shapes and time order.

        Raises:
            ValueError: If the cube does not have shape (n, 17, 13, 4) matching the times, or the times are not
                strictly increasing whole hours.
        """
        expected = (len(self.times), *GFS_SHAPE, 4)
        if self.cube.shape != expected:
            raise ValueError(f"cube must have shape {expected}, got {self.cube.shape}")
        if not self.times.is_monotonic_increasing or self.times.has_duplicates:
            raise ValueError("times must be strictly increasing")
        if (self.times != self.times.floor("h")).any():
            raise ValueError("times must be whole hours")

    def __len__(self) -> int:
        """Return the number of frames.

        Returns:
            Number of hourly frames.
        """
        return len(self.times)

    @property
    def hours(self) -> np.ndarray:
        """Hour of the day (UTC) of every frame.

        Returns:
            Integer array of shape (n,).
        """
        return self.times.hour.to_numpy()

    def row_of(self, time: pd.Timestamp) -> int:
        """Return the frame index of an exact valid time.

        Args:
            time: A valid time present in the series.

        Returns:
            The frame index.

        Raises:
            KeyError: If the time is not in the series.
        """
        return int(self.times.get_loc(time))


def absolute_hours(times: pd.DatetimeIndex) -> np.ndarray:
    """Hours elapsed since 1970-01-01 for every time (unit-agnostic, as in training).

    Args:
        times: The valid times.

    Returns:
        Integer array of shape (n,).
    """
    return ((times - EPOCH) // pd.Timedelta(hours=1)).to_numpy()


def day_numbers(times: pd.DatetimeIndex) -> np.ndarray:
    """Day index (days since 2024-01-01) of every time, the grouping key of the daily statistics.

    Args:
        times: The valid times.

    Returns:
        Integer array of shape (n,).
    """
    return ((times.normalize() - DAY_ZERO) // pd.Timedelta(days=1)).to_numpy()


def neighbour_rows(times: pd.DatetimeIndex, offset: int) -> np.ndarray:
    """Frame index of hour t + offset for every frame, with the training rule for missing hours.

    When hour t + offset is not in the series, the closest existing hour between t + offset and t is used
    (the rule of ``jadnet.data.preprocessing.context_indices``, ``jadnet.kridge`` and ``jadnet.mos``).

    Args:
        times: The valid times of the series.
        offset: Hour offset (negative = earlier, positive = later).

    Returns:
        Integer array of shape (n,).
    """
    if offset == 0:
        return np.arange(len(times))
    hours = absolute_hours(times)
    position = {h: i for i, h in enumerate(hours)}
    step = -1 if offset > 0 else 1
    return np.array([next(position[h + k] for k in range(offset, step, step) if h + k in position) for h in hours])


def first_rows(times: pd.DatetimeIndex) -> np.ndarray:
    """Frame index of the first frame of each frame's UTC day (00 UTC when present).

    Args:
        times: The valid times of the series.

    Returns:
        Integer array of shape (n,).
    """
    return pd.Series(np.arange(len(times))).groupby(day_numbers(times)).transform("min").to_numpy()


def hour_positions(hours: np.ndarray, fitted: tuple[int, ...], model: str) -> np.ndarray:
    """Position of every hour of the day on the hour axis of a model's coefficients.

    Args:
        hours: Hours of the day (UTC) to look up.
        fitted: Hours of the day with fitted coefficients, in the order of the hour axis.
        model: Model name used in the error message.

    Returns:
        Integer array of the same length as ``hours``.

    Raises:
        ValueError: If an hour has no fitted coefficients.
    """
    missing = sorted(set(hours.tolist()) - set(fitted))
    if missing:
        raise ValueError(f"The {model} has no coefficients for the hours {missing} UTC")
    return np.array([fitted.index(hour) for hour in hours], dtype=int)
