"""Persistence of prediction requests and their per-cell values in Supabase Postgres."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from uuid import UUID

from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

SCHEMA_PATH = Path(__file__).resolve().parents[1] / "sql" / "schema.sql"

PREDICTION_COLUMNS = ("id", "valid_time", "grid_row", "grid_col", "rh", "t", "u", "v")


@dataclass(frozen=True)
class PredictionRun:
    id: UUID
    created_at: datetime
    model_name: str
    model_version: str
    valid_times: list[datetime]
    cell_count: int
    latency_ms: float


class PredictionRepository:
    def __init__(self, pool: ConnectionPool) -> None:
        self._pool = pool

    def create_schema(self) -> None:
        with self._pool.connection() as conn:
            conn.execute(SCHEMA_PATH.read_text())

    def ping(self) -> bool:
        try:
            with self._pool.connection(timeout=5) as conn:
                conn.execute("select 1")
            return True
        except Exception:
            return False

    def save(self, run: PredictionRun, rows: list[tuple]) -> None:
        """Stores the run and its rows (ordered as PREDICTION_COLUMNS) in one transaction."""
        with self._pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
            cur.execute(
                "insert into public.prediction_requests"
                " (id, created_at, model_name, model_version, valid_times, cell_count, latency_ms)"
                " values (%s, %s, %s, %s, %s, %s, %s)",
                (run.id, run.created_at, run.model_name, run.model_version, run.valid_times, run.cell_count, run.latency_ms),
            )
            with cur.copy(f"copy public.predictions (request_id, {', '.join(PREDICTION_COLUMNS)}) from stdin") as copy:
                for row in rows:
                    copy.write_row((run.id, *row))

    def get(self, prediction_id: UUID) -> tuple[PredictionRun, list[dict]] | None:
        with self._pool.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            cur.execute("select * from public.prediction_requests where id = %s", (prediction_id,))
            run = cur.fetchone()
            if run is None:
                return None
            cur.execute(
                f"select {', '.join(PREDICTION_COLUMNS)} from public.predictions"
                " where request_id = %s order by valid_time, grid_row, grid_col",
                (prediction_id,),
            )
            return PredictionRun(**run), cur.fetchall()
