"""Wires settings, database, vector store, embedder and LLM into one object held on app.state."""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass

import httpx
import psycopg
import psycopg_pool

from ..config import Settings
from ..db.migrate import ensure_schema_current
from ..rag.embeddings import Embedder, build_embedder
from ..rag.generator import AnswerGenerator
from ..rag.llm import LLMClient, build_llm
from ..rag.pgvector_store import PostgresVectorIndex
from ..rag.retriever import Retriever
from ..rag.vectorstore import VectorIndex, VectorStore
from ..security.rate_limit import FailureTracker, SlidingWindowLimiter
from ..utils.errors import DatabaseError
from .db import Database, DocumentRepository
from .postgres_db import PostgresDatabase, create_pg_pool

log = logging.getLogger("rag.services")


@dataclass
class Services:
    settings: Settings
    db: DocumentRepository
    vectors: VectorIndex
    embedder: Embedder
    retriever: Retriever
    generator: AnswerGenerator
    limiter: SlidingWindowLimiter
    login_failures: FailureTracker
    http: httpx.AsyncClient
    index_semaphore: asyncio.Semaphore
    pool: object | None = None

    def close(self) -> None:
        self.vectors.close()
        self.db.close()
        if self.pool is not None:
            self.pool.close()


def build_services(settings: Settings, *, llm: LLMClient | None = None, embedder: Embedder | None = None,
                   http: httpx.AsyncClient | None = None) -> Services:
    """llm/embedder overrides exist for tests; production always builds the real providers."""
    settings.ensure_valid(check_llm=llm is None, check_embeddings=embedder is None)
    pool = None
    db: DocumentRepository
    vectors: VectorIndex
    if settings.is_postgres:
        try:
            pool = create_pg_pool(
                settings.normalized_database_url,
                min_size=settings.db_pool_min,
                max_size=settings.db_pool_max,
                timeout=settings.db_connect_timeout,
            )
            with pool.connection() as conn:
                with conn.transaction():
                    ensure_schema_current(conn)
            db = PostgresDatabase(pool)
            vectors = PostgresVectorIndex(pool, settings.embedding_fingerprint, settings.embedding_dim)
        except (psycopg.Error, psycopg_pool.PoolTimeout) as exc:
            if pool is not None:
                pool.close()
            raise DatabaseError("Could not connect to PostgreSQL database.") from exc
        except Exception:
            if pool is not None:
                pool.close()
            raise
    else:
        db = Database(settings.db_path)
        vectors = VectorStore(settings.chroma_path, settings.embedding_fingerprint)

    http_client = http or httpx.AsyncClient(
        timeout=httpx.Timeout(30.0, connect=10.0), follow_redirects=False,
        limits=httpx.Limits(max_connections=20, max_keepalive_connections=10),
    )
    try:
        effective_embedder = embedder or build_embedder(settings, http_client)
        effective_llm = llm or build_llm(settings, http_client)
        stale = db.fail_stale_processing()
        if stale:
            log.warning("stale_documents_failed", extra={"fields": {"count": stale}})
    except Exception:
        if pool is not None:
            pool.close()
        raise
    return Services(
        settings=settings, db=db, vectors=vectors, embedder=effective_embedder,
        retriever=Retriever(effective_embedder, vectors), generator=AnswerGenerator(effective_llm),
        limiter=SlidingWindowLimiter(),
        login_failures=FailureTracker(settings.login_max_failures, settings.login_lockout_seconds),
        http=http_client, index_semaphore=asyncio.Semaphore(settings.max_concurrent_indexing), pool=pool,
    )
