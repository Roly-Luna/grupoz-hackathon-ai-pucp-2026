"""Persistence of the conversation log in Supabase Postgres."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool

SCHEMA_PATH = Path(__file__).resolve().parent / "sql" / "schema.sql"


@dataclass(frozen=True)
class ConversationTurn:
    thread_id: str
    user_message: str
    ai_message: str
    tool_calls: list[dict]
    model: str
    latency_ms: float


class ConversationRepository:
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

    def save(self, turn: ConversationTurn) -> tuple[int, datetime]:
        """Stores one user/agent exchange and returns its (id, created_at)."""
        with self._pool.connection() as conn, conn.transaction():
            conn.execute(
                "insert into public.agent_threads (thread_id) values (%s)"
                " on conflict (thread_id) do update set updated_at = now()",
                (turn.thread_id,),
            )
            row = conn.execute(
                "insert into public.agent_messages"
                " (thread_id, user_message, ai_message, tool_calls, model, latency_ms)"
                " values (%s, %s, %s, %s, %s, %s) returning id, created_at",
                (turn.thread_id, turn.user_message, turn.ai_message, Jsonb(turn.tool_calls), turn.model, turn.latency_ms),
            ).fetchone()
        return row["id"], row["created_at"]
