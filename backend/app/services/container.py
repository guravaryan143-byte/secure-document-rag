"""Wires settings, database, vector store, embedder and LLM into one object held on app.state."""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass

import httpx

from ..config import Settings
from ..rag.embeddings import Embedder, build_embedder
from ..rag.generator import AnswerGenerator
from ..rag.llm import LLMClient, build_llm
from ..rag.retriever import Retriever
from ..rag.vectorstore import VectorStore
from ..security.rate_limit import FailureTracker, SlidingWindowLimiter
from .db import Database

log = logging.getLogger("rag.services")


@dataclass
class Services:
    settings: Settings
    db: Database
    vectors: VectorStore
    embedder: Embedder
    retriever: Retriever
    generator: AnswerGenerator
    limiter: SlidingWindowLimiter
    login_failures: FailureTracker
    http: httpx.AsyncClient
    index_semaphore: asyncio.Semaphore


def build_services(settings: Settings, *, llm: LLMClient | None = None, embedder: Embedder | None = None,
                   http: httpx.AsyncClient | None = None) -> Services:
    """llm/embedder overrides exist for tests; production always builds the real providers."""
    settings.ensure_valid(check_llm=llm is None, check_embeddings=embedder is None)
    http = http or httpx.AsyncClient(
        timeout=httpx.Timeout(30.0, connect=10.0), follow_redirects=False,
        limits=httpx.Limits(max_connections=20, max_keepalive_connections=10),
    )
    embedder = embedder or build_embedder(settings, http)
    llm = llm or build_llm(settings, http)
    db = Database(settings.db_path)
    vectors = VectorStore(settings.chroma_path, settings.embedding_fingerprint)
    stale = db.fail_stale_processing()
    if stale:
        log.warning("stale_documents_failed", extra={"fields": {"count": stale}})
    return Services(
        settings=settings, db=db, vectors=vectors, embedder=embedder,
        retriever=Retriever(embedder, vectors), generator=AnswerGenerator(llm),
        limiter=SlidingWindowLimiter(),
        login_failures=FailureTracker(settings.login_max_failures, settings.login_lockout_seconds),
        http=http, index_semaphore=asyncio.Semaphore(settings.max_concurrent_indexing),
    )
