"""PostgreSQL + pgvector tests (unit tests always run; live PG tests run when TEST_DATABASE_URL is set)."""
from __future__ import annotations

import os
import sys
import uuid
from contextlib import contextmanager
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

import psycopg
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app.config import ConfigError, Settings
from app.db.migrate import apply_migrations, discover_migrations, ensure_schema_current, validate_embedding_dim
from app.main import create_app
from app.rag.embeddings import HashEmbedder
from app.rag.pgvector_store import PostgresVectorIndex, _vector_literal
from app.services.db import Database
from app.services.postgres_db import PostgresDatabase
from app.utils.errors import DatabaseError, VectorStoreError
from app.utils.logging import redact
from app.rag.vectorstore import VectorStore
from conftest import ROOT, make_settings
from fakes import FakeLLM, REPORT_PAGES, make_pdf


# ---------------------------------------------------------------------------
# Always-run unit tests (no PostgreSQL instance required)
# ---------------------------------------------------------------------------


def test_postgres_settings_and_url_normalization(tmp_path):
    s = make_settings(
        tmp_path,
        database_url="postgres://user:pass@localhost:5432/db",
        embedding_dim=1024,
    )
    assert s.is_postgres is True
    assert s.normalized_database_url == "postgresql://user:pass@localhost:5432/db"
    assert s.embedding_fingerprint == "local:builtin:1024"
    assert s.problems(check_llm=False, check_embeddings=False) == []

    bad_scheme = make_settings(tmp_path, database_url="mysql://user:pass@localhost/db")
    assert any("DATABASE_URL" in p for p in bad_scheme.problems(check_llm=False, check_embeddings=False))

    too_wide = make_settings(tmp_path, database_url="postgresql://user:pass@localhost/db", embedding_dim=3072)
    assert any("EMBEDDING_DIM" in p for p in too_wide.problems(check_llm=False, check_embeddings=False))


def test_logging_redacts_postgres_dsn_passwords():
    dirty = "failed connecting to postgresql://raguser:SuperSecretPgPass@db.internal:5432/marginalia"
    clean = redact(dirty)
    assert "SuperSecretPgPass" not in clean
    assert clean == "failed connecting to postgresql://raguser:[REDACTED]@db.internal:5432/marginalia"


def test_migration_discovery_and_dim_validation():
    migrations = discover_migrations()
    assert [m[0] for m in migrations] == ["001_initial"]
    assert validate_embedding_dim(1024) == 1024
    with pytest.raises(ValueError):
        validate_embedding_dim(2001)
    with pytest.raises(ValueError):
        validate_embedding_dim(0)


def test_pgvector_literal_rejects_bad_dimension_or_nonfinite():
    assert _vector_literal([0.5, -0.5], 2) == "[0.5,-0.5]"
    with pytest.raises(VectorStoreError):
        _vector_literal([0.5], 2)
    with pytest.raises(VectorStoreError):
        _vector_literal([0.5, float("nan")], 2)


def test_pg_vector_index_methods_require_user_id():
    store = PostgresVectorIndex.__new__(PostgresVectorIndex)
    store._dim = 2
    with pytest.raises(VectorStoreError):
        store.query([0.1, 0.2], user_id="", document_ids=None, top_k=5)
    with pytest.raises(VectorStoreError):
        store.delete_document("", str(uuid.uuid4()))
    with pytest.raises(VectorStoreError):
        store.list_chunk_locations("", str(uuid.uuid4()))


def test_postgres_db_commits_inside_transaction_context():
    events: list[str] = []

    class FakeCursor:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def execute(self, sql, params=None):
            events.append("execute")
            return self

        def fetchone(self):
            return None

    class FakeTx:
        def __enter__(self):
            events.append("tx_enter")
            return self

        def __exit__(self, exc_type, *args):
            events.append("tx_rollback" if exc_type else "tx_commit")
            return False

    class FakeConn:
        def transaction(self):
            return FakeTx()

        def cursor(self, **kwargs):
            return FakeCursor()

    class FakePool:
        @contextmanager
        def connection(self):
            yield FakeConn()

    db = PostgresDatabase(FakePool())  # type: ignore[arg-type]
    user = db.create_user("alice", "hash")
    assert user.username == "alice"
    assert events == ["tx_enter", "execute", "tx_commit"]


def test_database_error_returns_safe_503_without_leaking_credentials(ctx):
    def fail(*a, **k):
        raise DatabaseError("postgresql://user:SecretPgPass99@localhost/db connection lost")

    ctx.app.state.services.db.list_documents = fail
    h = ctx.register()
    r = ctx.client.get("/api/documents", headers=h)
    assert r.status_code == 503
    assert r.json()["error"]["code"] == "DATABASE_UNAVAILABLE"
    assert "SecretPgPass99" not in r.text and "postgresql://" not in r.text


# ---------------------------------------------------------------------------
# Live PostgreSQL + pgvector tests (set TEST_DATABASE_URL=postgresql://...)
# ---------------------------------------------------------------------------


def _with_search_path(dsn: str, schema: str) -> str:
    parsed = urlparse(dsn)
    params = [(k, v) for k, v in parse_qsl(parsed.query, keep_blank_values=True) if k != "options"]
    params.append(("options", f"-csearch_path={schema},public"))
    return urlunparse(parsed._replace(query=urlencode(params)))


@pytest.fixture
def pg_schema():
    raw_dsn = os.environ.get("TEST_DATABASE_URL", "").strip()
    if not raw_dsn:
        pytest.skip("TEST_DATABASE_URL not set; skipping live PostgreSQL tests")
    if raw_dsn.startswith("postgres://"):
        raw_dsn = "postgresql://" + raw_dsn[len("postgres://"):]

    schema = f"test_{uuid.uuid4().hex[:12]}"
    with psycopg.connect(raw_dsn, autocommit=True) as admin:
        admin.execute("CREATE EXTENSION IF NOT EXISTS vector")
        admin.execute(psycopg.sql.SQL("CREATE SCHEMA {}").format(psycopg.sql.Identifier(schema)))
    scoped_dsn = _with_search_path(raw_dsn, schema)
    try:
        yield raw_dsn, scoped_dsn, schema
    finally:
        with psycopg.connect(raw_dsn, autocommit=True) as admin:
            admin.execute(psycopg.sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(psycopg.sql.Identifier(schema)))


def _make_pg_ctx(tmp_path, pg_dsn: str, **overrides):
    settings = make_settings(tmp_path, database_url=pg_dsn, **overrides)
    llm = FakeLLM()
    app = create_app(settings, llm=llm)
    client = TestClient(app, base_url="http://testserver", raise_server_exceptions=False)
    client.__enter__()
    return client, llm, settings, app


def test_live_pg_migrations_idempotent_and_fail_fast(tmp_path, pg_schema):
    raw_dsn, scoped_dsn, schema = pg_schema

    # App refuses to start when migrations have not been applied yet.
    settings = make_settings(tmp_path, database_url=scoped_dsn)
    with pytest.raises(ConfigError) as exc, TestClient(create_app(settings, llm=FakeLLM())):
        pass
    assert "scripts/migrate.py" in str(exc.value)

    # First migration applies 001_initial; second run is a no-op.
    assert apply_migrations(raw_dsn, embedding_dim=1024, schema=schema) == ["001_initial"]
    assert apply_migrations(raw_dsn, embedding_dim=1024, schema=schema) == []

    with psycopg.connect(scoped_dsn) as conn:
        with conn.transaction():
            ensure_schema_current(conn)


def test_live_pg_end_to_end_auth_upload_retrieval_citations_and_delete(tmp_path, pg_schema):
    raw_dsn, scoped_dsn, schema = pg_schema
    apply_migrations(raw_dsn, embedding_dim=1024, schema=schema)

    client, llm, _, app = _make_pg_ctx(tmp_path, scoped_dsn)
    try:
        r = client.post("/api/auth/register", json={"username": "alice", "password": "correct-horse-battery"})
        assert r.status_code == 201
        token = r.json()["access_token"]
        headers = {"Authorization": f"Bearer {token}"}

        ready = client.get("/api/health/ready")
        assert ready.status_code == 200 and ready.json()["checks"] == {"database": "ok", "vector_store": "ok"}

        up = client.post(
            "/api/documents/upload",
            headers=headers,
            files={"file": ("report.pdf", make_pdf(REPORT_PAGES), "application/pdf")},
        )
        assert up.status_code == 202
        doc = up.json()

        listed = client.get("/api/documents", headers=headers).json()["documents"]
        assert len(listed) == 1 and listed[0]["status"] == "ready" and listed[0]["chunks"] >= 3

        llm.handler = lambda s, u: '{"answer": "Revenue rose 18% in 2025.", "support": "explicit", "used_sources": [1]}'
        q = client.post("/api/query", headers=headers, json={"question": "What was the revenue growth in 2025?"})
        assert q.status_code == 200
        body = q.json()
        assert body["answered"] is True and body["grounding"] == "explicit"
        assert body["sources"][0]["page"] == 1
        assert body["sources"][0]["location"] == "Page 1"
        assert body["sources"][0]["document"] == "report.pdf"
        assert body["sources"][0]["document_id"] == doc["id"]

        miss = client.post("/api/query", headers=headers, json={"question": "What is the capital of France?"})
        assert miss.status_code == 200 and miss.json()["answered"] is False and miss.json()["reason"] == "low_relevance"

        deleted = client.delete(f"/api/documents/{doc['id']}", headers=headers)
        assert deleted.status_code == 200 and deleted.json()["deleted"] is True
        assert client.get("/api/documents", headers=headers).json()["documents"] == []
        assert app.state.services.vectors.count() == 0
    finally:
        client.__exit__(None, None, None)


def test_live_pg_cross_tenant_isolation_and_cascade(tmp_path, pg_schema):
    raw_dsn, scoped_dsn, schema = pg_schema
    apply_migrations(raw_dsn, embedding_dim=1024, schema=schema)

    client, _, _, app = _make_pg_ctx(tmp_path, scoped_dsn)
    try:
        alice = {"Authorization": f"Bearer {client.post('/api/auth/register', json={'username': 'alice', 'password': 'correct-horse-battery'}).json()['access_token']}"}
        bobby = {"Authorization": f"Bearer {client.post('/api/auth/register', json={'username': 'bobby', 'password': 'correct-horse-battery'}).json()['access_token']}"}
        alice_id = client.get("/api/auth/me", headers=alice).json()["id"]
        bobby_id = client.get("/api/auth/me", headers=bobby).json()["id"]

        doc = client.post(
            "/api/documents/upload",
            headers=alice,
            files={"file": ("secret.pdf", make_pdf(REPORT_PAGES), "application/pdf")},
        ).json()

        assert client.get("/api/documents", headers=bobby).json()["documents"] == []
        assert client.get(f"/api/documents/{doc['id']}/sources", headers=bobby).status_code == 404
        assert client.delete(f"/api/documents/{doc['id']}", headers=bobby).status_code == 404
        foreign_q = client.post("/api/query", headers=bobby, json={"question": "revenue?", "document_ids": [doc["id"]]})
        missing_q = client.post("/api/query", headers=bobby, json={"question": "revenue?", "document_ids": [str(uuid.uuid4())]})
        assert foreign_q.status_code == missing_q.status_code == 404
        assert foreign_q.json()["error"]["code"] == missing_q.json()["error"]["code"]

        vec = HashEmbedder()._embed("revenue growth 2025")
        store = app.state.services.vectors
        assert store.query(vec, user_id=bobby_id, document_ids=None, top_k=5) == []
        assert store.query(vec, user_id=bobby_id, document_ids=[doc["id"]], top_k=5) == []
        assert store.query(vec, user_id=alice_id, document_ids=None, top_k=5)
        store.delete_document(bobby_id, doc["id"])
        assert store.list_chunk_locations(alice_id, doc["id"])

        # Direct SQL DELETE FROM documents cascades to chunks via FK ON DELETE CASCADE
        with psycopg.connect(scoped_dsn) as conn:
            with conn.transaction():
                conn.execute("DELETE FROM documents WHERE id = %s", (uuid.UUID(doc["id"]),))
                remaining = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        assert remaining == 0
    finally:
        client.__exit__(None, None, None)


def test_live_pg_fingerprint_mismatch_and_sql_injection_and_sqlite_migration(tmp_path, pg_schema):
    raw_dsn, scoped_dsn, schema = pg_schema
    apply_migrations(raw_dsn, embedding_dim=1024, schema=schema)

    # Mismatched dimension / fingerprint fails fast
    c1, _, _, _ = _make_pg_ctx(tmp_path, scoped_dsn)
    c1.__exit__(None, None, None)

    bad_settings = make_settings(
        tmp_path,
        database_url=scoped_dsn,
        embedding_provider="openai",
        embedding_model="text-embedding-3-small",
        embedding_api_key=SecretStr("sk-test-SENTINEL-placeholder"),
    )
    with pytest.raises(VectorStoreError), TestClient(create_app(bad_settings, llm=FakeLLM())):
        pass

    bad_dim_settings = make_settings(tmp_path, database_url=scoped_dsn, embedding_dim=1536)
    with pytest.raises(VectorStoreError), TestClient(create_app(bad_dim_settings, llm=FakeLLM())):
        pass

    # SQL injection payload stays inert
    c2, _, _, _ = _make_pg_ctx(tmp_path, scoped_dsn)
    try:
        r = c2.post("/api/auth/login", json={"username": "alice' OR '1'='1", "password": "x' OR '1'='1"})
        assert r.status_code == 401
    finally:
        c2.__exit__(None, None, None)

    # SQLite + Chroma migration script test (dry run + actual migration into a fresh schema)
    src_db_path = tmp_path / "src_app.db"
    src_chroma = tmp_path / "src_chroma"
    sdb = Database(src_db_path)
    user = sdb.create_user("migrated_user", "scrypt$fakehash")
    doc = sdb.create_document(user_id=user.id, filename="mig.pdf", file_type="pdf", size_bytes=123, pages=1)
    from app.rag.splitter import split_pages
    from app.rag.loader import PageText
    chunks = split_pages([PageText(1, "Quarterly margin growth reached 22% in Europe.")], document_id=doc.id, user_id=user.id, filename="mig.pdf", chunk_size=500, chunk_overlap=50)
    import asyncio
    embs = asyncio.run(HashEmbedder(1024).embed_documents([c.text for c in chunks]))
    svs = VectorStore(src_chroma, "local:builtin:1024")
    svs.add_chunks(chunks, embs)
    sdb.update_document(doc.id, status="ready", chunks=len(chunks), user_id=user.id)

    sys.path.insert(0, str(ROOT / "scripts"))
    from migrate_sqlite_chroma_to_postgres import migrate_data

    mig_schema = f"mig_{uuid.uuid4().hex[:10]}"
    with psycopg.connect(raw_dsn, autocommit=True) as admin:
        admin.execute(psycopg.sql.SQL("CREATE SCHEMA {}").format(psycopg.sql.Identifier(mig_schema)))
    try:
        mig_dsn = _with_search_path(raw_dsn, mig_schema)
        apply_migrations(raw_dsn, embedding_dim=1024, schema=mig_schema)

        dry = migrate_data(
            sqlite_path=src_db_path,
            chroma_dir=src_chroma,
            database_url=mig_dsn,
            embedding_dim=1024,
            embedding_fingerprint="local:builtin:1024",
            dry_run=True,
        )
        assert dry == {"users": 1, "documents": 1, "chunks": len(chunks)}
        with psycopg.connect(mig_dsn) as conn:
            assert conn.execute("SELECT COUNT(*) FROM users").fetchone()[0] == 0

        real = migrate_data(
            sqlite_path=src_db_path,
            chroma_dir=src_chroma,
            database_url=mig_dsn,
            embedding_dim=1024,
            embedding_fingerprint="local:builtin:1024",
            dry_run=False,
        )
        assert real == {"users": 1, "documents": 1, "chunks": len(chunks)}
        with psycopg.connect(mig_dsn) as conn:
            assert conn.execute("SELECT username FROM users").fetchone()[0] == "migrated_user"
            assert conn.execute("SELECT COUNT(*) FROM chunks WHERE user_id = %s", (uuid.UUID(user.id),)).fetchone()[0] == len(chunks)
    finally:
        with psycopg.connect(raw_dsn, autocommit=True) as admin:
            admin.execute(psycopg.sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(psycopg.sql.Identifier(mig_schema)))
