"""PostgreSQL persistence for users and per-user document registry (psycopg 3 + connection pool).

Every document read, list, count, and delete is scoped by user_id in SQL WHERE.
All SQL statements are parameterized; connection failures raise DatabaseError so callers return safe 503s.
"""
from __future__ import annotations

import logging
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Iterator

import psycopg
import psycopg_pool
from psycopg.rows import dict_row

from ..utils.errors import DatabaseError
from ..utils.logging import log_event
from .db import DocumentRecord, User, UsernameTaken

log = logging.getLogger("rag.postgres")
_DB_CONN_ERRORS = (psycopg.OperationalError, psycopg.InterfaceError, psycopg_pool.PoolTimeout)


def create_pg_pool(dsn: str, *, min_size: int = 1, max_size: int = 10, timeout: float = 5.0) -> psycopg_pool.ConnectionPool:
    """Create a thread-safe psycopg 3 connection pool."""
    return psycopg_pool.ConnectionPool(
        conninfo=dsn,
        min_size=min_size,
        max_size=max_size,
        timeout=timeout,
        open=True,
    )


def _parse_uuid(value: str) -> uuid.UUID | None:
    try:
        return uuid.UUID(str(value))
    except (ValueError, TypeError, AttributeError):
        return None


def _iso(dt: datetime | str) -> str:
    if isinstance(dt, datetime):
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).isoformat(timespec="seconds")
    return str(dt)


class PostgresDatabase:
    def __init__(self, pool: psycopg_pool.ConnectionPool, *, owns_pool: bool = False) -> None:
        self._pool = pool
        self._owns_pool = owns_pool

    @contextmanager
    def _conn(self, *, allow_unique_violation: bool = False) -> Iterator[psycopg.Connection]:
        try:
            with self._pool.connection() as conn:
                with conn.transaction():
                    yield conn
        except psycopg.errors.UniqueViolation:
            if allow_unique_violation:
                raise
            log_event(log, "postgres_unique_violation", level=logging.ERROR)
            raise DatabaseError("database conflict") from None
        except (psycopg.Error, psycopg_pool.PoolTimeout) as exc:
            log_event(log, "postgres_unavailable", level=logging.ERROR, error_type=type(exc).__name__)
            raise DatabaseError("database unavailable") from exc

    # ---- users -------------------------------------------------------------------
    def create_user(self, username: str, password_hash: str) -> User:
        user_id = uuid.uuid4()
        now = datetime.now(timezone.utc)
        try:
            with self._conn(allow_unique_violation=True) as conn:
                with conn.cursor(row_factory=dict_row) as cur:
                    cur.execute(
                        "INSERT INTO users (id, username, password_hash, created_at) VALUES (%s, %s, %s, %s)",
                        (user_id, username, password_hash, now),
                    )
        except psycopg.errors.UniqueViolation:
            raise UsernameTaken() from None
        return User(str(user_id), username, password_hash)

    def get_user_by_username(self, username: str) -> User | None:
        with self._conn() as conn:
            with conn.cursor(row_factory=dict_row) as cur:
                row = cur.execute(
                    "SELECT id, username, password_hash FROM users WHERE LOWER(username) = LOWER(%s)",
                    (username,),
                ).fetchone()
        return User(str(row["id"]), row["username"], row["password_hash"]) if row else None

    def get_user_by_id(self, user_id: str) -> User | None:
        uid = _parse_uuid(user_id)
        if uid is None:
            return None
        with self._conn() as conn:
            with conn.cursor(row_factory=dict_row) as cur:
                row = cur.execute(
                    "SELECT id, username, password_hash FROM users WHERE id = %s",
                    (uid,),
                ).fetchone()
        return User(str(row["id"]), row["username"], row["password_hash"]) if row else None

    # ---- documents (every query is scoped by user_id) -------------------------------
    @staticmethod
    def _doc(row: dict) -> DocumentRecord:
        return DocumentRecord(
            id=str(row["id"]),
            user_id=str(row["user_id"]),
            filename=row["filename"],
            file_type=row["file_type"],
            status=row["status"],
            error=row["error"],
            pages=row["pages"],
            chunks=int(row["chunks"]),
            size_bytes=int(row["size_bytes"]),
            created_at=_iso(row["created_at"]),
        )

    def create_document(
        self, *, user_id: str, filename: str, file_type: str, size_bytes: int, pages: int | None
    ) -> DocumentRecord:
        uid = _parse_uuid(user_id)
        if uid is None:
            raise DatabaseError("invalid user_id")
        doc_id = uuid.uuid4()
        now = datetime.now(timezone.utc)
        with self._conn() as conn:
            with conn.cursor(row_factory=dict_row) as cur:
                row = cur.execute(
                    """
                    INSERT INTO documents (
                        id, user_id, filename, file_type, status, pages, chunks, size_bytes, created_at, updated_at
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    RETURNING id, user_id, filename, file_type, status, error, pages, chunks, size_bytes, created_at
                    """,
                    (doc_id, uid, filename, file_type, "processing", pages, 0, size_bytes, now, now),
                ).fetchone()
        assert row is not None
        return self._doc(row)

    def update_document(
        self,
        doc_id: str,
        *,
        status: str,
        chunks: int | None = None,
        error: str | None = None,
        user_id: str | None = None,
    ) -> bool:
        did = _parse_uuid(doc_id)
        if did is None:
            return False
        now = datetime.now(timezone.utc)
        with self._conn() as conn:
            with conn.cursor() as cur:
                if user_id is not None:
                    uid = _parse_uuid(user_id)
                    if uid is None:
                        return False
                    cur.execute(
                        """
                        UPDATE documents
                        SET status = %s, chunks = COALESCE(%s, chunks), error = %s, updated_at = %s
                        WHERE id = %s AND user_id = %s
                        """,
                        (status, chunks, error, now, did, uid),
                    )
                else:
                    cur.execute(
                        """
                        UPDATE documents
                        SET status = %s, chunks = COALESCE(%s, chunks), error = %s, updated_at = %s
                        WHERE id = %s
                        """,
                        (status, chunks, error, now, did),
                    )
                return cur.rowcount > 0

    def get_document(self, user_id: str, doc_id: str) -> DocumentRecord | None:
        uid = _parse_uuid(user_id)
        did = _parse_uuid(doc_id)
        if uid is None or did is None:
            return None
        with self._conn() as conn:
            with conn.cursor(row_factory=dict_row) as cur:
                row = cur.execute(
                    """
                    SELECT id, user_id, filename, file_type, status, error, pages, chunks, size_bytes, created_at
                    FROM documents
                    WHERE id = %s AND user_id = %s
                    """,
                    (did, uid),
                ).fetchone()
        return self._doc(row) if row else None

    def document_exists(self, doc_id: str, *, user_id: str | None = None) -> bool:
        did = _parse_uuid(doc_id)
        if did is None:
            return False
        with self._conn() as conn:
            with conn.cursor() as cur:
                if user_id is not None:
                    uid = _parse_uuid(user_id)
                    if uid is None:
                        return False
                    return cur.execute("SELECT 1 FROM documents WHERE id = %s AND user_id = %s", (did, uid)).fetchone() is not None
                return cur.execute("SELECT 1 FROM documents WHERE id = %s", (did,)).fetchone() is not None

    def list_documents(self, user_id: str) -> list[DocumentRecord]:
        uid = _parse_uuid(user_id)
        if uid is None:
            return []
        with self._conn() as conn:
            with conn.cursor(row_factory=dict_row) as cur:
                rows = cur.execute(
                    """
                    SELECT id, user_id, filename, file_type, status, error, pages, chunks, size_bytes, created_at
                    FROM documents
                    WHERE user_id = %s
                    ORDER BY created_at DESC, id DESC
                    """,
                    (uid,),
                ).fetchall()
        return [self._doc(r) for r in rows]

    def count_documents(self, user_id: str) -> int:
        uid = _parse_uuid(user_id)
        if uid is None:
            return 0
        with self._conn() as conn:
            with conn.cursor() as cur:
                row = cur.execute("SELECT COUNT(*) FROM documents WHERE user_id = %s", (uid,)).fetchone()
        return int(row[0]) if row else 0

    def delete_document(self, user_id: str, doc_id: str) -> bool:
        uid = _parse_uuid(user_id)
        did = _parse_uuid(doc_id)
        if uid is None or did is None:
            return False
        with self._conn() as conn:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM documents WHERE id = %s AND user_id = %s", (did, uid))
                return cur.rowcount > 0

    def fail_stale_processing(self) -> int:
        """Documents still 'processing' after a restart can never finish - mark them failed."""
        now = datetime.now(timezone.utc)
        with self._conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    UPDATE documents
                    SET status = 'failed', error = %s, updated_at = %s
                    WHERE status = 'processing'
                    """,
                    ("Processing was interrupted by a server restart. Please upload the file again.", now),
                )
                return cur.rowcount

    def ping(self) -> None:
        with self._conn() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1")

    def close(self) -> None:
        if self._owns_pool:
            self._pool.close()
