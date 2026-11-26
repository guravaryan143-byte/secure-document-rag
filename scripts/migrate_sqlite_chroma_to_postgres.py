#!/usr/bin/env python3
"""Migrate existing SQLite + ChromaDB data into PostgreSQL + pgvector.

Usage:
    python scripts/migrate_sqlite_chroma_to_postgres.py --dry-run
    python scripts/migrate_sqlite_chroma_to_postgres.py
"""
from __future__ import annotations

import argparse
import sqlite3
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

import chromadb  # noqa: E402
from chromadb.config import Settings as ChromaSettings  # noqa: E402
import psycopg  # noqa: E402
from psycopg.rows import dict_row  # noqa: E402

from app.config import load_settings  # noqa: E402
from app.db.migrate import ensure_schema_current  # noqa: E402
from app.rag.pgvector_store import _vector_literal  # noqa: E402
from app.rag.vectorstore import COLLECTION  # noqa: E402
from app.utils.logging import redact  # noqa: E402


def _parse_ts(raw: str) -> datetime:
    dt = datetime.fromisoformat(raw)
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


def _read_sqlite(sqlite_path: Path) -> tuple[list[dict], list[dict]]:
    if not sqlite_path.exists():
        raise FileNotFoundError(f"SQLite database not found: {sqlite_path}")
    conn = sqlite3.connect(f"file:{sqlite_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        users = [dict(r) for r in conn.execute("SELECT id, username, password_hash, created_at FROM users").fetchall()]
        docs = [
            dict(r)
            for r in conn.execute(
                "SELECT id, user_id, filename, file_type, status, error, pages, chunks, size_bytes, created_at, updated_at FROM documents"
            ).fetchall()
        ]
    finally:
        conn.close()
    return users, docs


def _read_chroma(chroma_dir: Path) -> tuple[str | None, list[dict]]:
    if not chroma_dir.exists():
        return None, []
    client = chromadb.PersistentClient(
        path=str(chroma_dir),
        settings=ChromaSettings(anonymized_telemetry=False, allow_reset=False),
    )
    existing = {c.name for c in client.list_collections()}
    if COLLECTION not in existing:
        return None, []
    col = client.get_collection(COLLECTION)
    stored_fp = (col.metadata or {}).get("embedding_fingerprint")
    data = col.get(include=["documents", "metadatas", "embeddings"])
    ids = data.get("ids") or []
    texts = data.get("documents") or []
    metas = data.get("metadatas") or []
    embs = data.get("embeddings")
    if embs is None:
        embs = []
    rows: list[dict] = []
    for chunk_id, text, meta, emb in zip(ids, texts, metas, embs):
        rows.append(
            {
                "id": str(meta.get("chunk_id") or chunk_id),
                "user_id": str(meta["user_id"]),
                "document_id": str(meta["document_id"]),
                "filename": str(meta["filename"]),
                "page_number": int(meta["page_number"]),
                "chunk_index": int(meta["chunk_index"]),
                "content": str(text),
                "embedding": [float(x) for x in emb],
            }
        )
    return stored_fp, rows


def migrate_data(
    *,
    sqlite_path: Path,
    chroma_dir: Path,
    database_url: str,
    embedding_dim: int,
    embedding_fingerprint: str,
    dry_run: bool = False,
    skip_existing: bool = False,
) -> dict[str, int]:
    users, docs = _read_sqlite(sqlite_path)
    chroma_fp, chunks = _read_chroma(chroma_dir)

    if chroma_fp:
        chroma_parts = chroma_fp.split(":")
        target_parts = embedding_fingerprint.split(":")
        # Older Chroma stores used provider:model without :dim suffix; allow matching prefix when dim matches vectors
        if len(chroma_parts) == 2 and len(target_parts) == 3 and chroma_parts != target_parts[:2]:
            raise RuntimeError(f"Chroma fingerprint {chroma_fp} does not match {embedding_fingerprint}")
        if len(chroma_parts) >= 3 and chroma_fp != embedding_fingerprint:
            raise RuntimeError(f"Chroma fingerprint {chroma_fp} does not match {embedding_fingerprint}")

    prepared_chunks = []
    for c in chunks:
        vec_literal = _vector_literal(c["embedding"], embedding_dim)
        prepared_chunks.append(
            (
                uuid.UUID(c["id"]),
                uuid.UUID(c["user_id"]),
                uuid.UUID(c["document_id"]),
                c["filename"],
                c["page_number"],
                c["chunk_index"],
                c["content"],
                vec_literal,
            )
        )

    prepared_users = [
        (uuid.UUID(u["id"]), u["username"], u["password_hash"], _parse_ts(u["created_at"])) for u in users
    ]
    prepared_docs = [
        (
            uuid.UUID(d["id"]),
            uuid.UUID(d["user_id"]),
            d["filename"],
            d["file_type"],
            d["status"],
            d["error"],
            d["pages"],
            int(d["chunks"]),
            int(d["size_bytes"]),
            _parse_ts(d["created_at"]),
            _parse_ts(d["updated_at"]),
        )
        for d in docs
    ]

    with psycopg.connect(database_url, autocommit=False) as conn:
        with conn.transaction():
            ensure_schema_current(conn)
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
                if not col or col["vec_type"] != f"vector({embedding_dim})":
                    found = col["vec_type"] if col else "missing"
                    raise RuntimeError(f"PostgreSQL chunks.embedding column is {found}, expected vector({embedding_dim})")

                row = cur.execute(
                    "SELECT value FROM app_metadata WHERE key = 'embedding_fingerprint'"
                ).fetchone()
                if row and row["value"] != embedding_fingerprint:
                    raise RuntimeError(
                        f"Target database fingerprint mismatch: {row['value']} != {embedding_fingerprint}"
                    )

                if dry_run:
                    return {"users": len(prepared_users), "documents": len(prepared_docs), "chunks": len(prepared_chunks)}

                cur.execute(
                    """
                    INSERT INTO app_metadata (key, value)
                    VALUES ('embedding_fingerprint', %s)
                    ON CONFLICT (key) DO NOTHING
                    """,
                    (embedding_fingerprint,),
                )

                conflict = " ON CONFLICT (id) DO NOTHING" if skip_existing else ""
                if prepared_users:
                    cur.executemany(
                        f"INSERT INTO users (id, username, password_hash, created_at) VALUES (%s, %s, %s, %s){conflict}",
                        prepared_users,
                    )
                if prepared_docs:
                    cur.executemany(
                        f"""
                        INSERT INTO documents (
                            id, user_id, filename, file_type, status, error, pages, chunks, size_bytes, created_at, updated_at
                        )
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s){conflict}
                        """,
                        prepared_docs,
                    )
                if prepared_chunks:
                    for i in range(0, len(prepared_chunks), 500):
                        cur.executemany(
                            f"""
                            INSERT INTO chunks (
                                id, user_id, document_id, filename, page_number, chunk_index, content, embedding
                            )
                            VALUES (%s, %s, %s, %s, %s, %s, %s, %s::vector){conflict}
                            """,
                            prepared_chunks[i : i + 500],
                        )

    return {"users": len(prepared_users), "documents": len(prepared_docs), "chunks": len(prepared_chunks)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Migrate Marginalia SQLite + Chroma data to PostgreSQL + pgvector.")
    parser.add_argument("--sqlite-path", type=Path, default=None, help="Path to source SQLite app.db")
    parser.add_argument("--chroma-dir", type=Path, default=None, help="Path to source Chroma persistence directory")
    parser.add_argument("--database-url", default=None, help="Target postgresql:// URL")
    parser.add_argument("--embedding-dim", type=int, default=None, help="Expected vector dimension")
    parser.add_argument("--fingerprint", default=None, help="Expected embedding fingerprint")
    parser.add_argument("--dry-run", action="store_true", help="Validate and report counts without writing")
    parser.add_argument("--skip-existing", action="store_true", help="Skip rows whose UUID already exists in Postgres")
    args = parser.parse_args(argv)

    settings = load_settings()
    dsn = args.database_url or settings.normalized_database_url
    if not dsn.startswith(("postgresql://", "postgres://")):
        print("ERROR: A postgresql:// DATABASE_URL is required.", file=sys.stderr)
        return 2
    if dsn.startswith("postgres://"):
        dsn = "postgresql://" + dsn[len("postgres://"):]

    sqlite_path = args.sqlite_path or (settings.data_path / "app.db")
    chroma_dir = args.chroma_dir or settings.chroma_path
    dim = args.embedding_dim if args.embedding_dim is not None else settings.embedding_dim
    fp = args.fingerprint or settings.embedding_fingerprint

    try:
        counts = migrate_data(
            sqlite_path=sqlite_path,
            chroma_dir=chroma_dir,
            database_url=dsn,
            embedding_dim=dim,
            embedding_fingerprint=fp,
            dry_run=args.dry_run,
            skip_existing=args.skip_existing,
        )
    except Exception as exc:
        print("ERROR:", redact(str(exc)), file=sys.stderr)
        return 1

    mode = "Dry run verified" if args.dry_run else "Migrated"
    print(f"{mode}: {counts['users']} users, {counts['documents']} documents, {counts['chunks']} chunks.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
