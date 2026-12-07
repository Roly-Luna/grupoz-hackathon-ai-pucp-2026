"""Persistence of the conversation log in Supabase Postgres."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool

SCHEMA_PATH = Path(__file__).resolve().parent / "sql" / "schema.sql"
TITLE_MAX_CHARS = 60
PREVIEW_MAX_CHARS = 120


@dataclass(frozen=True)
class ConversationTurn:
    thread_id: str
    user_message: str
    ai_message: str
    tool_calls: list[dict]
    model: str
    latency_ms: float


@dataclass(frozen=True)
class ThreadRow:
    """One conversation of the log, as listed in the history panel."""

    thread_id: str
    title: str
    created_at: datetime
    updated_at: datetime
    message_count: int
    last_message_preview: str


@dataclass(frozen=True)
class MessageRow:
    """One stored user/agent exchange."""

    id: int
    created_at: datetime
    user_message: str
    ai_message: str
    tool_calls: list[dict]
    latency_ms: float


def shorten(text: str, max_chars: int) -> str:
    """Collapses whitespace and truncates a text, ending with an ellipsis when cut.

    Args:
        text: Text to shorten.
        max_chars: Maximum length of the result, ellipsis included.

    Returns:
        The single-line text, at most ``max_chars`` characters long.
    """
    flat = re.sub(r"\s+", " ", text).strip()
    if len(flat) <= max_chars:
        return flat
    return flat[: max_chars - 1].rstrip() + "…"


def escape_like(value: str) -> str:
    r"""Escapes the LIKE wildcards of a value, for a pattern that uses ``escape '\'``.

    Args:
        value: Literal text to match.

    Returns:
        The text with ``\``, ``%`` and ``_`` escaped.
    """
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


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
        """Stores one user/agent exchange and returns its (id, created_at).

        One statement (one round trip to Supabase): it upserts the thread and inserts the message atomically.
        """
        with self._pool.connection() as conn:
            row = conn.execute(
                "with thread as ("
                "  insert into public.agent_threads (thread_id) values (%s)"
                "  on conflict (thread_id) do update set updated_at = now() returning thread_id"
                ")"
                " insert into public.agent_messages"
                " (thread_id, user_message, ai_message, tool_calls, model, latency_ms)"
                " select thread.thread_id, %s, %s, %s, %s, %s from thread returning id, created_at",
                (turn.thread_id, turn.user_message, turn.ai_message, Jsonb(turn.tool_calls), turn.model, turn.latency_ms),
            ).fetchone()
        return row["id"], row["created_at"]

    def list_threads(self, client_id: str, limit: int) -> list[ThreadRow]:
        """Lists the conversations of one browser, newest first.

        Args:
            client_id: Browser id; its threads are named ``"<client_id>.<random>"``.
            limit: Maximum number of threads to return.

        Returns:
            The threads whose id starts with ``"<client_id>."``, ordered by ``updated_at`` descending.
        """
        pattern = escape_like(client_id + ".") + "%"
        with self._pool.connection() as conn:
            rows = conn.execute(
                "select t.thread_id, t.created_at, t.updated_at, s.message_count,"
                "       f.user_message as first_user_message, l.ai_message as last_ai_message"
                " from public.agent_threads t"
                " cross join lateral (select count(*)::int as message_count from public.agent_messages m"
                "                     where m.thread_id = t.thread_id) s"
                " left join lateral (select m.user_message from public.agent_messages m"
                "                    where m.thread_id = t.thread_id order by m.created_at, m.id limit 1) f on true"
                " left join lateral (select m.ai_message from public.agent_messages m"
                "                    where m.thread_id = t.thread_id order by m.created_at desc, m.id desc limit 1) l on true"
                " where t.thread_id like %s escape '\\'"
                " order by t.updated_at desc, t.thread_id"
                " limit %s",
                (pattern, limit),
            ).fetchall()
        return [
            ThreadRow(
                thread_id=row["thread_id"],
                title=shorten(row["first_user_message"] or "Conversación", TITLE_MAX_CHARS),
                created_at=row["created_at"],
                updated_at=row["updated_at"],
                message_count=row["message_count"],
                last_message_preview=shorten(row["last_ai_message"] or "", PREVIEW_MAX_CHARS),
            )
            for row in rows
        ]

    def list_messages(self, thread_id: str) -> list[MessageRow] | None:
        """Returns the stored exchanges of a thread, oldest first.

        Args:
            thread_id: Conversation id.

        Returns:
            The exchanges, or None when the thread is not in the log.
        """
        with self._pool.connection() as conn:
            exists = conn.execute("select 1 from public.agent_threads where thread_id = %s", (thread_id,)).fetchone()
            if exists is None:
                return None
            rows = conn.execute(
                "select id, created_at, user_message, ai_message, tool_calls, latency_ms"
                " from public.agent_messages where thread_id = %s order by created_at, id",
                (thread_id,),
            ).fetchall()
        return [MessageRow(**row) for row in rows]

    def delete_thread(self, thread_id: str) -> bool:
        """Deletes a thread and, by cascade, its messages from the log.

        Args:
            thread_id: Conversation id.

        Returns:
            True when the thread existed in the log.
        """
        with self._pool.connection() as conn:
            row = conn.execute(
                "delete from public.agent_threads where thread_id = %s returning thread_id", (thread_id,)
            ).fetchone()
        return row is not None
