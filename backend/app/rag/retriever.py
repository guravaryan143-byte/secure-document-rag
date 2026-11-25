"""Query embedding -> tenant-scoped similarity search -> similarity threshold."""
from __future__ import annotations

import logging
from dataclasses import dataclass

from ..utils.aio import run_sync
from ..utils.logging import log_event
from .embeddings import Embedder
from .vectorstore import RetrievedChunk, VectorStore

log = logging.getLogger("rag.retriever")


@dataclass(frozen=True)
class RetrievalResult:
    chunks: list[RetrievedChunk]  # above threshold, best first
    candidates: int  # how many the vector search returned
    best_score: float


class Retriever:
    def __init__(self, embedder: Embedder, store: VectorStore) -> None:
        self.embedder, self.store = embedder, store

    async def retrieve(
        self, question: str, *, user_id: str, document_ids: list[str] | None, top_k: int, threshold: float
    ) -> RetrievalResult:
        query_vector = await self.embedder.embed_query(question)
        hits = await run_sync(self.store.query, query_vector, user_id=user_id, document_ids=document_ids, top_k=top_k)
        # Defence in depth: the DB filter should make this impossible; if it ever isn't, fail closed.
        safe = [h for h in hits if h.user_id == user_id]
        if len(safe) != len(hits):
            log_event(log, "cross_tenant_chunk_dropped", level=logging.CRITICAL, dropped=len(hits) - len(safe))
        kept = [h for h in safe if h.score >= threshold]
        best = max((h.score for h in safe), default=0.0)
        log_event(log, "retrieval_completed", candidates=len(safe), kept=len(kept), best_score=round(best, 3))
        return RetrievalResult(kept, len(safe), best)
