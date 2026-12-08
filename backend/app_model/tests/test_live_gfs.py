"""Tests of the current-GFS path (Open-Meteo): the cached provider and its two endpoints, without network.

Run from backend/app_model/:  python -m pytest tests/test_live_gfs.py -q
"""

from __future__ import annotations

import base64
from collections.abc import Iterator
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from service.core.live_gfs import WINDOW_FRAMES, LiveGfsProvider, default_day, to_series
from service.main import create_app
from tests.test_api import FakeForecaster, MemoryRepository

START = pd.Timestamp("2026-12-06T00:00")  # first downloaded hour (UTC)
HOURS = 120  # 2026-12-06 00 UTC to 2026-12-10 23 UTC: full windows for 12-07, 12-08 and 12-09


def download(hours: int = HOURS, start: pd.Timestamp = START) -> tuple[np.ndarray, np.ndarray]:
    """A fake Open-Meteo download in the layout of gfs_forecast.get_gfs_forecast.

    Args:
        hours: Number of hourly frames.
        start: Valid time of the first frame.

    Returns:
        X (hours, 17, 13, 4) and the times as YYYYMMDDHH.
    """
    cube = np.empty((hours, 17, 13, 4), dtype=np.float32)
    cube[..., 0], cube[..., 1], cube[..., 2], cube[..., 3] = 60.0, 280.0, 2.0, -1.0
    cube[..., 1] += np.arange(hours, dtype=np.float32)[:, None, None] * 0.01  # T marks the hour
    times = pd.date_range(start, periods=hours, freq="h").strftime("%Y%m%d%H").to_numpy()
    return cube, times


class FakeFetch:
    """Stands in for gfs_forecast.get_gfs_forecast: counts calls and can fail."""

    def __init__(self) -> None:
        """Start with no calls and no failure."""
        self.calls = 0
        self.fail: Exception | None = None

    def __call__(self, past_hours: int, forecast_hours: int) -> tuple[np.ndarray, np.ndarray]:
        """Return the fake download or raise the configured failure.

        Args:
            past_hours: Hours before now (unused).
            forecast_hours: Hours after now (unused).

        Returns:
            The download.
        """
        self.calls += 1
        if self.fail is not None:
            raise self.fail
        return download()


@pytest.fixture
def fetch() -> FakeFetch:
    """Provide the fake download function.

    Returns:
        The fake.
    """
    return FakeFetch()


@pytest.fixture
def provider(tmp_path: Path, fetch: FakeFetch) -> LiveGfsProvider:
    """Provide a provider with an empty cache folder.

    Args:
        tmp_path: Temporary folder.
        fetch: The fake download.

    Returns:
        The provider.
    """
    return LiveGfsProvider(tmp_path, fetch, max_age_h=3.0, wait_s=5.0)


@pytest.fixture
def client(provider: LiveGfsProvider) -> Iterator[TestClient]:
    """Provide a client of an app with the fake model, the in-memory storage and the provider.

    Args:
        provider: The provider.

    Yields:
        The client.
    """
    with TestClient(create_app(FakeForecaster(), MemoryRepository(), live_gfs=provider)) as test_client:
        yield test_client


def test_windows_list_days_with_full_49_hour_window(provider: LiveGfsProvider) -> None:
    snapshot = provider.get()
    assert sorted(snapshot.windows()) == [date(2026, 12, 7), date(2026, 12, 8), date(2026, 12, 9)]
    start, frames = snapshot.window(date(2026, 12, 8))
    assert start == pd.Timestamp("2026-12-07T12:00")
    assert frames.shape == (WINDOW_FRAMES, 17, 13, 4)
    assert frames[0, 0, 0, 1] == pytest.approx(280.0 + 36 * 0.01)  # hour 36 of the download


def test_to_series_cuts_at_the_first_missing_hour() -> None:
    cube, times = download(10)
    times = np.concatenate([times[:6], times[7:]])
    parsed, kept = to_series(cube[:9], times)
    assert len(parsed) == len(kept) == 6


def test_download_is_cached_in_memory_and_on_disk(tmp_path: Path, fetch: FakeFetch) -> None:
    first = LiveGfsProvider(tmp_path, fetch, wait_s=5.0)
    first.get()
    first.get()
    assert fetch.calls == 1
    second = LiveGfsProvider(tmp_path, fetch, wait_s=5.0)  # a restart reads latest.npz instead of downloading
    assert second.get().times[0] == START
    assert fetch.calls == 1


def test_failed_refresh_serves_the_previous_download_as_stale(provider: LiveGfsProvider, fetch: FakeFetch) -> None:
    provider.get()
    provider._snapshot = provider._snapshot.__class__(  # age the download beyond the refresh age
        times=provider.snapshot.times, cube=provider.snapshot.cube,
        fetched_at=datetime.now(UTC) - timedelta(hours=5))
    fetch.fail = RuntimeError("429 Too Many Requests")
    snapshot = provider.get()
    assert snapshot.stale
    assert "429" in (snapshot.error or "")


def test_no_download_at_all_answers_503(client: TestClient, fetch: FakeFetch) -> None:
    fetch.fail = ConnectionError("offline")
    response = client.get("/v1/gfs/latest")
    assert response.status_code == 503
    assert "offline" in response.json()["detail"]["message"]


def test_default_day_is_the_night_that_starts_this_evening_in_lima() -> None:
    days = [date(2026, 12, 7), date(2026, 12, 8), date(2026, 12, 9)]
    evening = datetime(2026, 12, 7, 23, 0, tzinfo=UTC)  # 18:00 of 12-07 in Lima
    assert default_day(days, evening) == date(2026, 12, 8)
    late = datetime(2026, 12, 10, 12, 0, tzinfo=UTC)
    assert default_day(days, late) == date(2026, 12, 9)
    assert default_day([], evening) is None


def test_latest_gfs_returns_the_cube_and_its_days(client: TestClient) -> None:
    response = client.get("/v1/gfs/latest")
    assert response.status_code == 200
    body = response.json()
    assert body["hours"] == HOURS and body["shape"] == [HOURS, 17, 13, 4]
    assert body["days"] == ["2026-12-07", "2026-12-08", "2026-12-09"]
    assert body["stale"] is False and body["variables"] == ["rh", "t", "u", "v"]
    cube = np.frombuffer(base64.b64decode(body["data"]), dtype="<f4").reshape(body["shape"])
    np.testing.assert_allclose(cube, download()[0])


def test_live_forecast_uses_the_49_hour_window_of_the_day(client: TestClient) -> None:
    response = client.post("/v1/forecasts/live", json={"day": "2026-12-08"})
    assert response.status_code == 201, response.text
    body = response.json()
    assert body["input"]["start_time"] == "2026-12-07T12:00:00Z" and body["input"]["hours"] == WINDOW_FRAMES
    assert body["forecasts"][0]["valid_time"] == "2026-12-08T00:00:00Z"
    assert len(body["forecasts"]) == 9 and body["warnings"] == []
    assert body["client_reference"].startswith("gfs-live 2026-12-08")


def test_live_forecast_rejects_a_day_without_window(client: TestClient) -> None:
    response = client.post("/v1/forecasts/live", json={"day": "2026-12-20"})
    assert response.status_code == 422
    assert "2026-12-08" in response.json()["detail"]["errors"][0]


def test_live_forecast_passes_the_options_through(client: TestClient) -> None:
    response = client.post("/v1/forecasts/live", json={
        "day": "2026-12-08", "target_times": ["2026-12-08T09:00:00Z"], "cells": [{"row": 35, "col": 17}],
        "mode": "fast", "client_reference": "chacra-1"})
    assert response.status_code == 201, response.text
    body = response.json()
    assert [f["valid_time"] for f in body["forecasts"]] == ["2026-12-08T09:00:00Z"]
    assert body["mode"] == "fast" and body["client_reference"] == "chacra-1"
    assert body["forecasts"][0]["cells"][0]["row"] == 35
