"""Persistence of forecasts in Postgres: one row per forecast and one row per predicted hour."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol
from uuid import UUID

import numpy as np
import psycopg
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from service.core.grid import VARIABLES, WRF_SHAPE
from service.core.modes import DEFAULT_MODE, ForecastMode

SCHEMA_PATH = Path(__file__).resolve().parents[1] / "sql" / "schema.sql"
PING_TIMEOUT_S = 5.0
logger = logging.getLogger(__name__)


class StorageUnavailableError(RuntimeError):
    """The database could not be reached or rejected the operation."""


@dataclass(frozen=True)
class ForecastRecord:
    """A stored forecast: its metadata and the predicted maps.

    Attributes:
        id: Forecast identifier.
        created_at: Creation time (UTC).
        model_name: Name of the model that produced it.
        model_version: Version of that model.
        client_reference: Free text sent by the client, if any.
        input_start: Valid time of the first GFS frame (UTC).
        input_hours: Number of hourly GFS frames received.
        target_times: Predicted valid times (UTC), increasing.
        latency_ms: Time spent by the model, in milliseconds.
        fields: Predicted maps, shape (len(target_times), 4, 70, 35), float32, channels rh, t, u, v.
        mode: Inference mode that produced it (``full`` or ``fast``).
    """

    id: UUID
    created_at: datetime
    model_name: str
    model_version: str
    client_reference: str | None
    input_start: datetime
    input_hours: int
    target_times: list[datetime]
    latency_ms: float
    fields: np.ndarray
    mode: ForecastMode = DEFAULT_MODE


class ForecastRepository(Protocol):
    """Storage used by the handlers (Postgres in production, in memory in the tests)."""

    def ping(self) -> bool:
        """Report whether the storage is reachable.

        Returns:
            True when a trivial query succeeds.
        """
        ...

    def save(self, record: ForecastRecord) -> None:
        """Store a forecast.

        Args:
            record: The forecast to store.

        Raises:
            StorageUnavailableError: If it could not be stored.
        """
        ...

    def get(self, forecast_id: UUID) -> ForecastRecord | None:
        """Load a forecast.

        Args:
            forecast_id: Its identifier.

        Returns:
            The forecast, or None when it does not exist.

        Raises:
            StorageUnavailableError: If the storage could not be read.
        """
        ...

    def delete(self, forecast_id: UUID) -> bool:
        """Remove a forecast and its maps.

        Args:
            forecast_id: Its identifier.

        Returns:
            True when it existed and was removed, False when it did not exist.

        Raises:
            StorageUnavailableError: If the storage could not be changed.
        """
        ...


class PostgresForecastRepository:
    """Forecasts in the tables ``public.forecasts`` and ``public.forecast_maps`` (see ``sql/schema.sql``)."""

    def __init__(self, pool: ConnectionPool) -> None:
        """Keep the connection pool.

        Args:
            pool: An open psycopg connection pool.
        """
        self._pool = pool
        self._schema_ready = False

    def ensure_schema(self) -> None:
        """Create the tables if they do not exist (idempotent; runs once per process).

        Raises:
            StorageUnavailableError: If the database could not be reached.
        """
        if self._schema_ready:
            return
        try:
            with self._pool.connection() as conn:
                conn.execute(SCHEMA_PATH.read_text())
        except psycopg.Error as error:
            raise StorageUnavailableError("Could not create the database schema") from error
        self._schema_ready = True
        logger.info("Database schema ready")

    def ping(self) -> bool:
        """Report whether the database answers.

        Returns:
            True when ``select 1`` succeeds within a few seconds.
        """
        try:
            with self._pool.connection(timeout=PING_TIMEOUT_S) as conn:
                conn.execute("select 1")
        except psycopg.Error:
            return False
        return True

    def save(self, record: ForecastRecord) -> None:
        """Store the forecast row and its maps in one transaction.

        Args:
            record: The forecast to store.

        Raises:
            StorageUnavailableError: If the database could not be reached or rejected the rows.
        """
        self.ensure_schema()
        maps = [(record.id, time, *(channel.ravel().tolist() for channel in frame))
                for time, frame in zip(record.target_times, record.fields, strict=True)]
        try:
            with self._pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    "insert into public.forecasts (id, created_at, model_name, model_version, client_reference,"
                    " input_start, input_hours, target_times, latency_ms, mode)"
                    " values (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
                    (record.id, record.created_at, record.model_name, record.model_version, record.client_reference,
                     record.input_start, record.input_hours, record.target_times, record.latency_ms,
                     record.mode.value),
                )
                cur.executemany(
                    "insert into public.forecast_maps (forecast_id, valid_time, rh, t, u, v)"
                    " values (%s, %s, %s::real[], %s::real[], %s::real[], %s::real[])",
                    maps,
                )
        except psycopg.Error as error:
            logger.exception("Could not store forecast %s", record.id)
            raise StorageUnavailableError("The forecast could not be stored") from error

    def get(self, forecast_id: UUID) -> ForecastRecord | None:
        """Load a forecast and its maps.

        The rows are read in binary format, so every ``real`` arrives exact whatever the server's
        ``extra_float_digits`` (with ``0`` the text output would round it to 6 significant digits, up to 5e-4 K on
        temperatures).

        Args:
            forecast_id: Its identifier.

        Returns:
            The forecast, or None when it does not exist.

        Raises:
            StorageUnavailableError: If the database could not be read.
        """
        self.ensure_schema()
        try:
            with self._pool.connection() as conn, conn.cursor(row_factory=dict_row, binary=True) as cur:
                cur.execute("select * from public.forecasts where id = %s", (forecast_id,))
                row = cur.fetchone()
                if row is None:
                    return None
                cur.execute("select rh, t, u, v from public.forecast_maps where forecast_id = %s"
                            " order by valid_time", (forecast_id,))
                maps = cur.fetchall()
        except psycopg.Error as error:
            logger.exception("Could not read forecast %s", forecast_id)
            raise StorageUnavailableError("The forecast could not be read") from error
        return record_from_rows(row, maps)

    def delete(self, forecast_id: UUID) -> bool:
        """Remove a forecast; its ``forecast_maps`` rows go with it (``on delete cascade``).

        Args:
            forecast_id: Its identifier.

        Returns:
            True when it existed and was removed, False when it did not exist.

        Raises:
            StorageUnavailableError: If the database could not be reached or rejected the deletion.
        """
        self.ensure_schema()
        try:
            with self._pool.connection() as conn, conn.cursor() as cur:
                cur.execute("delete from public.forecasts where id = %s", (forecast_id,))
                deleted = cur.rowcount > 0
        except psycopg.Error as error:
            logger.exception("Could not delete forecast %s", forecast_id)
            raise StorageUnavailableError("The forecast could not be deleted") from error
        return deleted


def record_from_rows(row: dict[str, Any], maps: list[dict[str, Any]]) -> ForecastRecord:
    """Rebuild a forecast from its database rows.

    Args:
        row: The ``forecasts`` row.
        maps: The ``forecast_maps`` rows, ordered by valid time.

    Returns:
        The forecast, with UTC times, float32 maps, the latency rounded back to 0.1 ms (it is stored as ``real``) and
        its mode.
    """
    fields = np.array([[m[name] for name in VARIABLES] for m in maps], dtype=np.float32)
    return ForecastRecord(
        id=row["id"],
        created_at=row["created_at"].astimezone(UTC),
        model_name=row["model_name"],
        model_version=row["model_version"],
        client_reference=row["client_reference"],
        input_start=row["input_start"].astimezone(UTC),
        input_hours=row["input_hours"],
        target_times=[time.astimezone(UTC) for time in row["target_times"]],
        latency_ms=round(float(row["latency_ms"]), 1),
        fields=fields.reshape(len(maps), len(VARIABLES), *WRF_SHAPE),
        mode=ForecastMode(row["mode"]),
    )
