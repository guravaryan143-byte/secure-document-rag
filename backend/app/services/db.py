"""SQLite persistence for users and the per-user document registry (stdlib only, parameterised SQL).

Every document query takes user_id, so a document can only be read, listed or deleted by its owner.
For multi-instance production, swap this module for PostgreSQL - the method names are the contract.
"""
from __future__ import annotations

import sqlite3
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator, Protocol


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass(frozen=True)
class User:
    id: str
    username: str
    password_hash: str


@dataclass(frozen=True)
class DocumentRecord:
    id: str
    user_id: str
    filename: str
    file_type: str
    status: str
    error: str | None
    pages: int | None
    chunks: int
    size_bytes: int
    created_at: str


_SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id TEXT PRIMARY KEY,
    username TEXT NOT NULL UNIQUE COLLATE NOCASE,
    password_hash TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    filename TEXT NOT NULL,
    file_type TEXT NOT NULL,
    status TEXT NOT NULL,
    error TEXT,
    pages INTEGER,
    chunks INTEGER NOT NULL DEFAULT 0,
    size_bytes INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_documents_user ON documents(user_id, created_at);
"""


class UsernameTaken(Exception):
    pass


class DocumentRepository(Protocol):
    """Contract for user and per-user document persistence."""

    def create_user(self, username: str, password_hash: str) -> User: ...
    def get_user_by_username(self, username: str) -> User | None: ...
    def get_user_by_id(self, user_id: str) -> User | None: ...
    def create_document(
        self, *, user_id: str, filename: str, file_type: str, size_bytes: int, pages: int | None
    ) -> DocumentRecord: ...
    def update_document(
        self, doc_id: str, *, status: str, chunks: int | None = None, error: str | None = None, user_id: str | None = None
    ) -> bool: ...
    def get_document(self, user_id: str, doc_id: str) -> DocumentRecord | None: ...
    def document_exists(self, doc_id: str, *, user_id: str | None = None) -> bool: ...
    def list_documents(self, user_id: str) -> list[DocumentRecord]: ...
    def count_documents(self, user_id: str) -> int: ...
    def delete_document(self, user_id: str, doc_id: str) -> bool: ...
    def fail_stale_processing(self) -> int: ...
    def ping(self) -> None: ...
    def close(self) -> None: ...


class Database:
    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as conn:
            conn.executescript(_SCHEMA)
            conn.execute("PRAGMA journal_mode=WAL")

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path, timeout=10)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    # ---- users -------------------------------------------------------------------
    def create_user(self, username: str, password_hash: str) -> User:
        user = User(str(uuid.uuid4()), username, password_hash)
        try:
            with self._conn() as c:
                c.execute("INSERT INTO users(id, username, password_hash, created_at) VALUES (?,?,?,?)",
                          (user.id, user.username, user.password_hash, _now()))
        except sqlite3.IntegrityError:
            raise UsernameTaken() from None
        return user

    def get_user_by_username(self, username: str) -> User | None:
        with self._conn() as c:
            row = c.execute("SELECT id, username, password_hash FROM users WHERE username = ?", (username,)).fetchone()
        return User(row["id"], row["username"], row["password_hash"]) if row else None

    def get_user_by_id(self, user_id: str) -> User | None:
        with self._conn() as c:
            row = c.execute("SELECT id, username, password_hash FROM users WHERE id = ?", (user_id,)).fetchone()
        return User(row["id"], row["username"], row["password_hash"]) if row else None

    # ---- documents (every query is scoped by user_id) -------------------------------
    @staticmethod
    def _doc(row: sqlite3.Row) -> DocumentRecord:
        return DocumentRecord(row["id"], row["user_id"], row["filename"], row["file_type"], row["status"], row["error"],
                              row["pages"], row["chunks"], row["size_bytes"], row["created_at"])

    def create_document(self, *, user_id: str, filename: str, file_type: str, size_bytes: int, pages: int | None) -> DocumentRecord:
        doc_id, now = str(uuid.uuid4()), _now()  # server-generated ID; never taken from the client
        with self._conn() as c:
            c.execute("INSERT INTO documents(id,user_id,filename,file_type,status,pages,chunks,size_bytes,created_at,updated_at)"
                      " VALUES (?,?,?,?,?,?,?,?,?,?)",
                      (doc_id, user_id, filename, file_type, "processing", pages, 0, size_bytes, now, now))
        doc = self.get_document(user_id, doc_id)
        assert doc is not None
        return doc

    def update_document(
        self, doc_id: str, *, status: str, chunks: int | None = None, error: str | None = None, user_id: str | None = None
    ) -> bool:
        with self._conn() as c:
            if user_id is not None:
                cur = c.execute(
                    "UPDATE documents SET status=?, chunks=COALESCE(?, chunks), error=?, updated_at=? WHERE id=? AND user_id=?",
                    (status, chunks, error, _now(), doc_id, user_id),
                )
            else:
                cur = c.execute(
                    "UPDATE documents SET status=?, chunks=COALESCE(?, chunks), error=?, updated_at=? WHERE id=?",
                    (status, chunks, error, _now(), doc_id),
                )
        return cur.rowcount > 0

    def get_document(self, user_id: str, doc_id: str) -> DocumentRecord | None:
        with self._conn() as c:
            row = c.execute("SELECT * FROM documents WHERE id = ? AND user_id = ?", (doc_id, user_id)).fetchone()
        return self._doc(row) if row else None

    def document_exists(self, doc_id: str, *, user_id: str | None = None) -> bool:
        with self._conn() as c:
            if user_id is not None:
                return c.execute("SELECT 1 FROM documents WHERE id = ? AND user_id = ?", (doc_id, user_id)).fetchone() is not None
            return c.execute("SELECT 1 FROM documents WHERE id = ?", (doc_id,)).fetchone() is not None

    def list_documents(self, user_id: str) -> list[DocumentRecord]:
        with self._conn() as c:
            rows = c.execute("SELECT * FROM documents WHERE user_id = ? ORDER BY created_at DESC, rowid DESC", (user_id,)).fetchall()
        return [self._doc(r) for r in rows]

    def count_documents(self, user_id: str) -> int:
        with self._conn() as c:
            return c.execute("SELECT COUNT(*) FROM documents WHERE user_id = ?", (user_id,)).fetchone()[0]

    def delete_document(self, user_id: str, doc_id: str) -> bool:
        with self._conn() as c:
            return c.execute("DELETE FROM documents WHERE id = ? AND user_id = ?", (doc_id, user_id)).rowcount > 0

    def fail_stale_processing(self) -> int:
        """Documents still 'processing' after a restart can never finish - mark them failed."""
        with self._conn() as c:
            return c.execute("UPDATE documents SET status='failed', error=?, updated_at=? WHERE status='processing'",
                             ("Processing was interrupted by a server restart. Please upload the file again.", _now())).rowcount

    def ping(self) -> None:
        with self._conn() as c:
            c.execute("SELECT 1")

    def close(self) -> None:
        pass
