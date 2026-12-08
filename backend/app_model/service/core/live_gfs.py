"""The current GFS forecast from Open-Meteo, cached on disk, in the layout the model reads.

``service/core/gfs_forecast.py`` (the official download function of the hackathon) fetches the GFS 0.25° forecast of
the 17 x 13 grid from Open-Meteo. This module wraps it for a server:

* one download is shared by every request and kept in memory and on disk (``latest.npz``), refreshed when it is older
  than ``max_age_h`` (Open-Meteo's free plan counts every download of the grid as about 221 calls);
* a request never waits more than ``wait_s`` seconds for a refresh: when Open-Meteo is slow, rate-limited or down, the
  previous download is served and flagged ``stale``, as the participant guide recommends;
* it lists the days whose recommended 49-hour window (12 UTC of the previous day to 12 UTC of the next day) is
  complete, and cuts that window out for ``POST /v1/forecasts``.

The model and the request format are the same as for any other GFS input: this module only provides the frames.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from service.core.grid import GFS_SHAPE

logger = logging.getLogger(__name__)

SOURCE = "Open-Meteo, modelo gfs_global (GFS 0.25°), descargado con gfs_forecast.py del repositorio oficial"
CACHE_FILE = "latest.npz"
ONE_HOUR = pd.Timedelta(hours=1)
# The recommended request window of day D: 12 UTC of D-1 to 12 UTC of D+1 (GET /v1/model, recommended_window).
WINDOW_START = pd.Timedelta(hours=-12)
WINDOW_FRAMES = 49
LIMA_OFFSET = timedelta(hours=-5)

# (X (H, 17, 13, 4) float32, times 'YYYYMMDDHH' UTC), the return value of gfs_forecast.get_gfs_forecast.
Fetch = Callable[[int, int], tuple[np.ndarray, np.ndarray]]


class LiveGfsUnavailableError(RuntimeError):
    """No GFS download is available yet (first download still running or failed, and no cache on disk)."""


@dataclass(frozen=True)
class LiveGfs:
    """One download of the GFS forecast.

    Attributes:
        times: Valid time of every frame (UTC, timezone-naive), consecutive whole hours.
        cube: Fields of shape (n, 17, 13, 4), float32: RH (%), T (K), U and V (m/s); row 0 north, column 0 west.
        fetched_at: When it was downloaded from Open-Meteo (aware UTC).
        stale: Whether it is older than the refresh age because the last refresh failed or is still running.
        error: Why the last refresh failed, when it did.
    """

    times: pd.DatetimeIndex
    cube: np.ndarray
    fetched_at: datetime
    stale: bool = False
    error: str | None = None

    def windows(self) -> dict[date, int]:
        """Days whose full 49-hour window is in the download.

        Returns:
            For every such day D (UTC date), the index of its first frame (12 UTC of D-1).
        """
        index = {t: i for i, t in enumerate(self.times)}
        days = sorted({t.normalize() for t in self.times})
        found = {}
        for day in days:
            first = day + WINDOW_START
            start = index.get(first)
            if start is not None and index.get(first + (WINDOW_FRAMES - 1) * ONE_HOUR) == start + WINDOW_FRAMES - 1:
                found[day.date()] = start
        return found

    def window(self, day: date) -> tuple[pd.Timestamp, np.ndarray]:
        """The 49-hour window of a day.

        Args:
            day: A day listed by ``windows``.

        Returns:
            The valid time of the first frame and the frames, shape (49, 17, 13, 4).

        Raises:
            KeyError: If the day has no full window in the download.
        """
        start = self.windows()[day]
        return self.times[start], self.cube[start:start + WINDOW_FRAMES]


def default_day(available: list[date], now: datetime | None = None) -> date | None:
    """The day to forecast when the client does not choose one: the next night in Lima.

    Day D covers 00 UTC of D to 00 UTC of D+1, that is 19:00 of D-1 to 19:00 of D in Lima, so the night that starts
    this evening in Lima is day ``Lima today + 1``.

    Args:
        available: Days with a full window, increasing.
        now: Current time (aware); default now.

    Returns:
        That day when available, else the first later day, else the last available day; None when there is none.
    """
    if not available:
        return None
    lima_today = ((now or datetime.now(UTC)) + LIMA_OFFSET).date()
    wanted = lima_today + timedelta(days=1)
    later = [day for day in available if day >= wanted]
    return later[0] if later else available[-1]


def to_series(cube: np.ndarray, times: np.ndarray) -> tuple[pd.DatetimeIndex, np.ndarray]:
    """Parse a download and keep its first run of consecutive hours.

    Args:
        cube: Fields (H, 17, 13, 4).
        times: Valid times as ``YYYYMMDDHH`` (UTC).

    Returns:
        The times (naive UTC) and the fields, both cut at the first missing hour.

    Raises:
        ValueError: If the shape is wrong or nothing is left.
    """
    if cube.ndim != 4 or cube.shape[1:] != (*GFS_SHAPE, 4) or len(cube) != len(times):
        raise ValueError(f"unexpected GFS download of shape {cube.shape} with {len(times)} times")
    index = pd.to_datetime(pd.Series(times).astype(str), format="%Y%m%d%H")
    gaps = np.flatnonzero(np.diff(index.to_numpy()) != np.timedelta64(1, "h"))
    end = int(gaps[0]) + 1 if len(gaps) else len(index)
    if end == 0:
        raise ValueError("empty GFS download")
    return pd.DatetimeIndex(index[:end]), np.ascontiguousarray(cube[:end], dtype=np.float32)


class LiveGfsProvider:
    """Shares one cached GFS download between requests and refreshes it in the background."""

    def __init__(self, cache_dir: Path, fetch: Fetch, max_age_h: float = 3.0, past_hours: int = 48,
                 forecast_hours: int = 120, wait_s: float = 20.0) -> None:
        """Create the provider and load the previous download from disk, if any.

        Args:
            cache_dir: Folder of ``latest.npz`` (created when missing).
            fetch: Downloads ``(past_hours, forecast_hours)`` of GFS; ``gfs_forecast.get_gfs_forecast`` in production.
            max_age_h: Age after which a download is refreshed.
            past_hours: Hours before now to download (the window of today starts at 12 UTC of yesterday).
            forecast_hours: Hours after now to download.
            wait_s: How long a request waits for a refresh before it gets the previous download.
        """
        self.cache_file = cache_dir / CACHE_FILE
        self.fetch = fetch
        self.max_age = timedelta(hours=max_age_h)
        self.past_hours = past_hours
        self.forecast_hours = forecast_hours
        self.wait_s = wait_s
        self._lock = threading.Lock()
        self._done = threading.Event()
        self._done.set()
        self._thread: threading.Thread | None = None
        self._snapshot: LiveGfs | None = self._read_cache()
        self._error: str | None = None

    @property
    def snapshot(self) -> LiveGfs | None:
        """The latest download as it is, fresh or not, without refreshing it.

        Returns:
            The download, or None.
        """
        return self._snapshot

    def _read_cache(self) -> LiveGfs | None:
        """Load the previous download from disk.

        Returns:
            The download, or None when there is no readable cache.
        """
        try:
            with np.load(self.cache_file) as data:
                times, cube = to_series(data["X"], data["times"])
                fetched_at = datetime.fromisoformat(str(data["fetched_at"]))
        except FileNotFoundError:
            return None
        except (OSError, KeyError, ValueError) as error:
            logger.warning("Ignoring unreadable GFS cache %s: %s", self.cache_file, error)
            return None
        logger.info("GFS cache loaded: %d hours from %s (downloaded %s)", len(times), times[0], fetched_at)
        return LiveGfs(times=times, cube=cube, fetched_at=fetched_at)

    def _write_cache(self, cube: np.ndarray, times: np.ndarray, fetched_at: datetime) -> None:
        """Save a download atomically (write to a temporary file, then rename).

        Args:
            cube: Fields (H, 17, 13, 4).
            times: Valid times ``YYYYMMDDHH``.
            fetched_at: Download time (aware UTC).
        """
        try:
            self.cache_file.parent.mkdir(parents=True, exist_ok=True)
            partial = self.cache_file.with_suffix(".partial.npz")
            np.savez_compressed(partial, X=cube, times=np.asarray(times).astype(str),  # str, not object: no pickle
                                fetched_at=np.array(fetched_at.isoformat()))
            partial.replace(self.cache_file)
        except OSError as error:
            logger.warning("Could not write the GFS cache %s: %s", self.cache_file, error)

    def _refresh(self) -> None:
        """Download the forecast once and publish it (runs in the background thread)."""
        started = time.perf_counter()
        try:
            cube, times = self.fetch(self.past_hours, self.forecast_hours)
            series_times, series_cube = to_series(np.asarray(cube), np.asarray(times))
        except Exception as error:  # noqa: BLE001 - any failure of the download keeps the previous one in service
            self._error = f"{type(error).__name__}: {error}"[:300]
            logger.warning("GFS download from Open-Meteo failed: %s", self._error)
        else:
            fetched_at = datetime.now(UTC)
            self._write_cache(np.asarray(cube), np.asarray(times), fetched_at)
            self._snapshot = LiveGfs(times=series_times, cube=series_cube, fetched_at=fetched_at)
            self._error = None
            logger.info("GFS downloaded in %.1f s: %d hours, %s to %s", time.perf_counter() - started,
                        len(series_times), series_times[0], series_times[-1])
        finally:
            self._done.set()

    def start_refresh(self) -> threading.Event:
        """Start a background download unless one is running.

        Returns:
            The event set when the running download ends.
        """
        with self._lock:
            if self._done.is_set():
                self._done = threading.Event()
                self._thread = threading.Thread(target=self._refresh, name="gfs-refresh", daemon=True)
                self._thread.start()
            return self._done

    def is_fresh(self, snapshot: LiveGfs | None, now: datetime | None = None) -> bool:
        """Whether a download is younger than the refresh age.

        Args:
            snapshot: The download, or None.
            now: Current time (aware); default now.

        Returns:
            True when it exists and is young enough.
        """
        return snapshot is not None and (now or datetime.now(UTC)) - snapshot.fetched_at < self.max_age

    def get(self) -> LiveGfs:
        """The current GFS forecast.

        Returns:
            The latest download; flagged ``stale`` (with the error, if any) when it is older than the refresh age
            because the refresh failed or did not finish within ``wait_s`` seconds.

        Raises:
            LiveGfsUnavailableError: When there is no download at all yet.
        """
        snapshot = self._snapshot
        if self.is_fresh(snapshot):
            return snapshot
        # Without any download the first one may take a while (5 calls to Open-Meteo): wait longer for it.
        self.start_refresh().wait(self.wait_s if snapshot is not None else max(self.wait_s, 90.0))
        snapshot = self._snapshot
        if snapshot is None:
            raise LiveGfsUnavailableError(
                "Todavía no hay una descarga del GFS de Open-Meteo"
                + (f" (último error: {self._error})" if self._error else " (la descarga está en curso)")
                + "; reintenta en unos segundos.")
        if self.is_fresh(snapshot):
            return snapshot
        return replace(snapshot, stale=True, error=self._error)
