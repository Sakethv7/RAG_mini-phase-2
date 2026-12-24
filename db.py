"""Plain SQL against Supabase Postgres (ADR-9, ADR-12). Tables are in db/schema.sql.

This role skips row level security, so the user id in each query is the real guard.
Errors are psycopg.Error; the server decides what they mean.
"""
import os
from typing import Optional

import psycopg
from psycopg.rows import dict_row


# libpq error text can quote parts of DATABASE_URL, password included. Log only these reasons.
_CONNECT_REASONS = (
    ("password authentication failed", "password rejected"),
    ("translate host name", "host not found"),
    ("resolve host", "host not found"),
    ("timeout", "timed out"),
    ('missing "="', "DATABASE_URL is malformed"),
    ("invalid", "DATABASE_URL is malformed"),
)


def _connect() -> psycopg.Connection:
    # prepare_threshold=None: Supabase's pooler does not support prepared statements.
    try:
        return psycopg.connect(os.environ["DATABASE_URL"], connect_timeout=5,
                               prepare_threshold=None, row_factory=dict_row)
    except psycopg.Error as e:
        text = str(e).lower()
        reason = next((r for needle, r in _CONNECT_REASONS if needle in text), type(e).__name__)
        # "from None" keeps the original message out of tracebacks too.
        raise psycopg.OperationalError(f"database connection failed: {reason}") from None


def start_document(owner_id: str, filename: str) -> None:
    with _connect() as conn:
        conn.execute(
            """insert into documents (owner_id, filename, status) values (%s, %s, 'indexing')
               on conflict (owner_id, filename) do update set status = 'indexing', updated_at = now()""",
            (owner_id, filename))


def finish_document(owner_id: str, filename: str, status: str, chunks: int) -> None:
    with _connect() as conn:
        conn.execute(
            """update documents set status = %s, chunks = %s, updated_at = now()
               where owner_id = %s and filename = %s""",
            (status, chunks, owner_id, filename))


def list_documents(owner_id: str) -> list[dict]:
    with _connect() as conn:
        rows = conn.execute(
            """select filename, chunks, updated_at from documents
               where owner_id = %s and status = 'ready' order by filename""",
            (owner_id,)).fetchall()
    return [{"source": r["filename"], "chunks": r["chunks"],
             "latest_timestamp": r["updated_at"].isoformat()} for r in rows]


def record_event(user_id: Optional[str], route: str, status: int, latency_ms: int) -> None:
    with _connect() as conn:
        conn.execute(
            "insert into usage_events (user_id, route, status, latency_ms) values (%s, %s, %s, %s)",
            (user_id, route, status, latency_ms))


def take_question(user_id: str, limit: int) -> bool:
    """Count one question. False when none is left today (UTC). Atomic in one statement."""
    if limit < 1:
        return False
    with _connect() as conn:
        row = conn.execute(
            """insert into daily_usage (user_id, day, questions)
               values (%(user_id)s, (now() at time zone 'utc')::date, 1)
               on conflict (user_id, day)
               do update set questions = daily_usage.questions + 1
                 where daily_usage.questions < %(limit)s
               returning questions""",
            {"user_id": user_id, "limit": limit}).fetchone()
    return row is not None
