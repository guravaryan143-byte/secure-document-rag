"""pgvector-backed VectorIndex with mandatory tenant filtering.

Every read/delete/query filters by user_id in SQL WHERE, and refuses to run without user_id.
Embedding dimensions and provider:model:dim fingerprint are verified at startup via app_metadata
and the chunks.embedding column type.
"""
from __future__ import annotations

import logging
import math
import uuid
from contextlib import contextmanager
from typing import Iterator

import psycopg
import psycopg_pool
from pgvector import Vector
from psycopg.rows import dict_row

from ..utils.errors import VectorStoreError
from ..utils.logging import log_event
from .splitter import Chunk
from .vectorstore import RetrievedChunk

log = logging.getLogger("rag.pgvector")
_BATCH = 500
_PG_ERRORS = (psycopg.Error, psycopg_pool.PoolTimeout)


def _parse_uuid(value: str) -> uuid.UUID | None:
    try:
        return uuid.UUID(str(value))
    except (ValueError, TypeError, AttributeError):
        return None


def _vector_literal(vec: list[float], expected_dim: int) -> str:
    if len(vec) != expected_dim:
        raise VectorStoreError(f"embedding dimension mismatch (expected {expected_dim}, got {len(vec)})")
    for x in vec:
        if not math.isfinite(float(x)):
            raise VectorStoreError("non-finite embedding value")
    return Vector([float(x) for x in vec]).to_text()


class PostgresVectorIndex:
    def __init__(
        self,
        pool: psycopg_pool.ConnectionPool,
        embedding_fingerprint: str,
        embedding_dim: int,
        *,
        owns_pool: bool = False,
    ) -> None:
        self._pool = pool
        self._fingerprint = embedding_fingerprint
        self._dim = int(embedding_dim)
        self._owns_pool = owns_pool
        self._verify_schema_and_fingerprint()

    @contextmanager
    def _conn(self) -> Iterator[psycopg.Connection]:
        try:
            with self._pool.connection() as conn:
                with conn.transaction():
                    yield conn
        except _PG_ERRORS as exc:
            log_event(log, "pgvector_unavailable", level=logging.ERROR, error_type=type(exc).__name__)
            raise VectorStoreError("vector database unavailable") from exc

    def _verify_schema_and_fingerprint(self) -> None:
        try:
            with self._pool.connection() as conn:
                with conn.transaction():
                    with conn.cursor(row_factory=dict_row) as cur:
                        col = cur.execute(
                            """
                            SELECT format_type(a.atttypid, a.atttypmod) AS vec_type
                            FROM pg_attribute a
                            JOIN pg_class c ON c.oid = a.attrelid
                            JOIN pg_namespace n ON n.oid = c.relnamespace
                            WHERE n.nspname = current_schema()
                              AND c.relname = 'chunks'
                              AND a.attname = 'embedding'
                              AND a.attnum > 0
                            """
                        ).fetchone()
                        if not col or col["vec_type"] != f"vector({self._dim})":
                            found = col["vec_type"] if col else "missing"
                            raise VectorStoreError(
                                f"PostgreSQL chunks.embedding column is {found}, expected vector({self._dim}). "
                                "Re-create or migrate the vector column to match EMBEDDING_DIM."
                            )

                        cur.execute(
                            """
                            INSERT INTO app_metadata (key, value)
                            VALUES ('embedding_fingerprint', %s)
                            ON CONFLICT (key) DO NOTHING
                            """,
                            (self._fingerprint,),
                        )
                        row = cur.execute(
                            "SELECT value FROM app_metadata WHERE key = 'embedding_fingerprint'"
                        ).fetchone()
                        stored = row["value"] if row else None
                        if stored and stored != self._fingerprint:
                            raise VectorStoreError(
                                "The vector database was built with a different embedding model/provider or dimension. "
                                "Clear/recreate the index or restore matching EMBEDDING_* settings and re-upload documents."
                            )
        except VectorStoreError:
            raise
        except _PG_ERRORS as exc:
            log_event(log, "pgvector_init_failed", level=logging.ERROR, error_type=type(exc).__name__)
            raise VectorStoreError("could not initialize vector index") from exc

    # -- writes ------------------------------------------------------------------
    def add_chunks(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        if len(chunks) != len(embeddings):
            raise VectorStoreError("chunk/embedding count mismatch")
        if not chunks:
            return
        rows = []
        for chunk, emb in zip(chunks, embeddings):
            cid = _parse_uuid(chunk.chunk_id)
            uid = _parse_uuid(chunk.user_id)
            did = _parse_uuid(chunk.document_id)
            if cid is None or uid is None or did is None:
                raise VectorStoreError("invalid UUID in chunk metadata")
            vec_str = _vector_literal(emb, self._dim)
            rows.append((cid, uid, did, chunk.filename, int(chunk.page_number), int(chunk.chunk_index), chunk.text, vec_str))

        try:
            with self._conn() as conn:
                with conn.cursor() as cur:
                    for i in range(0, len(rows), _BATCH):
                        cur.executemany(
                            """
                            INSERT INTO chunks (
                                id, user_id, document_id, filename, page_number, chunk_index, content, embedding
                            )
                            VALUES (%s, %s, %s, %s, %s, %s, %s, %s::vector)
                            """,
                            rows[i : i + _BATCH],
                        )
        except VectorStoreError:
            raise
        except _PG_ERRORS as exc:
            log_event(log, "vector_write_failed", level=logging.ERROR, error_type=type(exc).__name__)
            raise VectorStoreError("vector write failed") from exc

    def delete_document(self, user_id: str, document_id: str) -> None:
        if not user_id:
            raise VectorStoreError("user_id is required for every delete")
        uid = _parse_uuid(user_id)
        did = _parse_uuid(document_id)
        if uid is None or did is None:
            return
        try:
            with self._conn() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        "DELETE FROM chunks WHERE user_id = %s AND document_id = %s",
                        (uid, did),
                    )
        except VectorStoreError:
            raise
        except _PG_ERRORS as exc:
            log_event(log, "vector_delete_failed", level=logging.ERROR, error_type=type(exc).__name__)
            raise VectorStoreError("vector delete failed") from exc

    # -- reads ---------------------------------------------------------------------
    def query(
        self, embedding: list[float], *, user_id: str, document_ids: list[str] | None, top_k: int
    ) -> list[RetrievedChunk]:
        if not user_id:
            raise VectorStoreError("user_id is required for every search")
        if document_ids is not None and not document_ids:
            return []
        uid = _parse_uuid(user_id)
        if uid is None:
            return []
        doc_uuids: list[uuid.UUID] | None = None
        if document_ids is not None:
            doc_uuids = [d for raw in document_ids if (d := _parse_uuid(raw)) is not None]
            if not doc_uuids:
                return []

        vec_str = _vector_literal(embedding, self._dim)
        try:
            with self._conn() as conn:
                with conn.cursor(row_factory=dict_row) as cur:
                    if doc_uuids is None:
                        rows = cur.execute(
                            """
                            SELECT id, document_id, user_id, filename, page_number, chunk_index, content,
                                   (embedding <=> %s::vector) AS dist
                            FROM chunks
                            WHERE user_id = %s
                            ORDER BY embedding <=> %s::vector ASC
                            LIMIT %s
                            """,
                            (vec_str, uid, vec_str, int(top_k)),
                        ).fetchall()
                    else:
                        rows = cur.execute(
                            """
                            SELECT id, document_id, user_id, filename, page_number, chunk_index, content,
                                   (embedding <=> %s::vector) AS dist
                            FROM chunks
                            WHERE user_id = %s AND document_id = ANY(%s::uuid[])
                            ORDER BY embedding <=> %s::vector ASC
                            LIMIT %s
                            """,
                            (vec_str, uid, doc_uuids, vec_str, int(top_k)),
                        ).fetchall()
        except VectorStoreError:
            raise
        except _PG_ERRORS as exc:
            log_event(log, "vector_query_failed", level=logging.ERROR, error_type=type(exc).__name__)
            raise VectorStoreError("vector query failed") from exc

        hits: list[RetrievedChunk] = []
        for row in rows:
            dist = float(row["dist"]) if row["dist"] is not None else 1.0
            score = 0.0 if math.isnan(dist) else max(0.0, min(1.0, 1.0 - dist))
            hits.append(
                RetrievedChunk(
                    chunk_id=str(row["id"]),
                    document_id=str(row["document_id"]),
                    user_id=str(row["user_id"]),
                    filename=str(row["filename"]),
                    page_number=int(row["page_number"]),
                    chunk_index=int(row["chunk_index"]),
                    text=str(row["content"]),
                    score=score,
                )
            )
        hits.sort(key=lambda h: h.score, reverse=True)
        return hits

    def list_chunk_locations(self, user_id: str, document_id: str) -> list[tuple[int, int, str]]:
        """(page_number, chunk_index, chunk_id) for one of the user's documents - no text."""
        if not user_id:
            raise VectorStoreError("user_id is required for every read")
        uid = _parse_uuid(user_id)
        did = _parse_uuid(document_id)
        if uid is None or did is None:
            return []
        try:
            with self._conn() as conn:
                with conn.cursor(row_factory=dict_row) as cur:
                    rows = cur.execute(
                        """
                        SELECT page_number, chunk_index, id
                        FROM chunks
                        WHERE user_id = %s AND document_id = %s
                        ORDER BY page_number ASC, chunk_index ASC, id ASC
                        """,
                        (uid, did),
                    ).fetchall()
        except VectorStoreError:
            raise
        except _PG_ERRORS as exc:
            log_event(log, "vector_read_failed", level=logging.ERROR, error_type=type(exc).__name__)
            raise VectorStoreError("vector read failed") from exc
        return [(int(r["page_number"]), int(r["chunk_index"]), str(r["id"])) for r in rows]

    def count(self) -> int:
        try:
            with self._conn() as conn:
                with conn.cursor() as cur:
                    row = cur.execute("SELECT COUNT(*) FROM chunks").fetchone()
            return int(row[0]) if row else 0
        except VectorStoreError:
            raise
        except _PG_ERRORS as exc:
            raise VectorStoreError("vector count failed") from exc

    def close(self) -> None:
        if self._owns_pool:
            self._pool.close()
