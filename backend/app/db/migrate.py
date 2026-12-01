"""Versioned, idempotent SQL migration runner for PostgreSQL + pgvector."""
from __future__ import annotations

import argparse
import hashlib
import re
import sys
from pathlib import Path

import psycopg
from psycopg import sql
from psycopg.rows import dict_row

from ..config import ConfigError, load_settings

MIGRATIONS_DIR = Path(__file__).resolve().parent / "migrations"
_MIGRATION_LOCK_KEY = 724019381
_SCHEMA_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def discover_migrations() -> list[tuple[str, str, Path]]:
    """Return sorted (version, sha256_checksum, path) for all .sql migrations."""
    items: list[tuple[str, str, Path]] = []
    for path in sorted(MIGRATIONS_DIR.glob("*.sql")):
        raw = path.read_text(encoding="utf-8")
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        items.append((path.stem, digest, path))
    return items


def validate_embedding_dim(embedding_dim: int) -> int:
    dim = int(embedding_dim)
    if not 1 <= dim <= 2000:
        raise ValueError("EMBEDDING_DIM must be between 1 and 2000 for PostgreSQL pgvector HNSW indexes")
    return dim


def _set_schema_search_path(conn: psycopg.Connection, schema: str | None) -> None:
    if schema is None:
        return
    if not _SCHEMA_RE.match(schema):
        raise ValueError("Invalid PostgreSQL schema name")
    conn.execute(sql.SQL("SET LOCAL search_path TO {}, public").format(sql.Identifier(schema)))


def get_applied_migrations(conn: psycopg.Connection) -> dict[str, str]:
    """Return {version: checksum} from current_schema().schema_migrations, or {} if uninitialized."""
    with conn.cursor(row_factory=dict_row) as cur:
        exists_row = cur.execute(
            """
            SELECT EXISTS (
                SELECT 1
                FROM information_schema.tables
                WHERE table_schema = current_schema()
                  AND table_name = 'schema_migrations'
            ) AS present
            """
        ).fetchone()
        if not exists_row or not exists_row["present"]:
            return {}
        rows = cur.execute("SELECT version, checksum FROM schema_migrations ORDER BY version").fetchall()
    return {str(r["version"]): str(r["checksum"]) for r in rows}


def pending_migrations(conn: psycopg.Connection) -> list[str]:
    applied = get_applied_migrations(conn)
    expected = discover_migrations()
    return [version for version, _, _ in expected if version not in applied]


def ensure_schema_current(conn: psycopg.Connection) -> None:
    """Fail fast on app startup if migrations have not been applied or are behind."""
    applied = get_applied_migrations(conn)
    expected = discover_migrations()
    missing = [version for version, _, _ in expected if version not in applied]
    if missing:
        raise ConfigError(
            f"PostgreSQL schema is not up to date (pending migrations: {', '.join(missing)}). "
            "Run: python scripts/migrate.py"
        )
    for version, digest, _ in expected:
        if applied.get(version) != digest:
            raise ConfigError(
                f"PostgreSQL migration {version} checksum mismatch; re-check migration history."
            )


def apply_migrations(dsn: str, *, embedding_dim: int = 1024, schema: str | None = None) -> list[str]:
    """Apply all pending migrations idempotently inside a transaction. Returns applied version names."""
    dim = validate_embedding_dim(embedding_dim)
    migrations = discover_migrations()
    applied_now: list[str] = []

    with psycopg.connect(dsn, autocommit=False) as conn:
        with conn.transaction():
            _set_schema_search_path(conn, schema)
            conn.execute("SELECT pg_advisory_xact_lock(%s)", (_MIGRATION_LOCK_KEY,))
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    version TEXT PRIMARY KEY,
                    checksum TEXT NOT NULL,
                    applied_at TIMESTAMPTZ NOT NULL DEFAULT now()
                )
                """
            )
            already = get_applied_migrations(conn)
            for version, digest, path in migrations:
                if version in already:
                    if already[version] != digest:
                        raise RuntimeError(f"Migration {version} was modified after it was already applied.")
                    continue
                raw_sql = path.read_text(encoding="utf-8")
                rendered_sql = raw_sql.replace("__EMBEDDING_DIM__", str(dim))
                conn.execute(rendered_sql)
                conn.execute(
                    "INSERT INTO schema_migrations (version, checksum) VALUES (%s, %s)",
                    (version, digest),
                )
                applied_now.append(version)
    return applied_now


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Apply Marginalia PostgreSQL migrations.")
    parser.add_argument("--database-url", default=None, help="PostgreSQL connection URL (defaults to DATABASE_URL from env/.env)")
    parser.add_argument("--embedding-dim", type=int, default=None, help="Vector dimension (defaults to EMBEDDING_DIM from env/.env)")
    parser.add_argument("--schema", default=None, help="Optional target schema name")
    parser.add_argument("--check", action="store_true", help="Check whether schema is up to date without applying migrations")
    parser.add_argument("--if-postgres", action="store_true", help="Exit 0 silently if DATABASE_URL is not PostgreSQL")
    args = parser.parse_args(argv)

    settings = load_settings()
    dsn = args.database_url or settings.normalized_database_url
    if not dsn.startswith(("postgresql://", "postgres://")):
        if args.if_postgres and not dsn:
            print("DATABASE_URL is empty (SQLite mode); skipping PostgreSQL migrations.")
            return 0
        if args.if_postgres and dsn.startswith("sqlite:///"):
            print("DATABASE_URL uses sqlite:///; skipping PostgreSQL migrations.")
            return 0
        print("ERROR: A postgresql:// DATABASE_URL is required (pass --database-url or set DATABASE_URL).", file=sys.stderr)
        return 2
    if dsn.startswith("postgres://"):
        dsn = "postgresql://" + dsn[len("postgres://"):]
    dim = args.embedding_dim if args.embedding_dim is not None else settings.embedding_dim

    if args.check:
        with psycopg.connect(dsn) as conn:
            with conn.transaction():
                _set_schema_search_path(conn, args.schema)
                pending = pending_migrations(conn)
        if pending:
            print(f"Pending migrations: {', '.join(pending)}")
            return 1
        print("Schema is up to date.")
        return 0

    applied = apply_migrations(dsn, embedding_dim=dim, schema=args.schema)
    if applied:
        print(f"Applied migrations ({len(applied)}): {', '.join(applied)}")
    else:
        print("0 migrations applied; schema is already up to date.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
