"""Question answering: scope -> retrieve -> validate context -> (only if relevant) LLM -> cited answer."""
from __future__ import annotations

import logging

from ..models.schemas import QueryResponse, Source
from ..rag.prompts import REFUSAL
from ..rag.validation import ContextChunk, build_context
from ..utils.aio import run_sync
from ..utils.errors import AppError, UpstreamError, VectorStoreError, upstream_to_app_error
from ..utils.logging import log_event
from .container import Services
from .db import User

log = logging.getLogger("rag.query")
SNIPPET_CHARS = 220


def location_label(page_number: int, chunk_index: int) -> str:
    return f"Page {page_number}" if page_number > 0 else f"Section {chunk_index + 1}"


def _source(ctx: ContextChunk) -> Source:
    c = ctx.chunk  # every field below comes from stored metadata, none from the LLM
    snippet = " ".join(ctx.text.split())
    return Source(document_id=c.document_id, document=c.filename, page=c.page_number or None,
                  location=location_label(c.page_number, c.chunk_index), chunk_id=c.chunk_id,
                  score=round(c.score, 3), snippet=snippet[:SNIPPET_CHARS] + ("…" if len(snippet) > SNIPPET_CHARS else ""))


def _refusal(reason: str) -> QueryResponse:
    return QueryResponse(answer=REFUSAL, answered=False, grounding="none", reason=reason, sources=[])  # type: ignore[arg-type]


async def answer_question(services: Services, user: User, question: str, document_ids: list[str] | None) -> QueryResponse:
    s = services.settings
    log_event(log, "query_received", user_id=user.id, question_chars=len(question), scoped=document_ids is not None)

    # 1. Authorisation: the search scope is built from the caller's OWN ready documents only.
    mine = await run_sync(services.db.list_documents, user.id)
    owned = {d.id: d for d in mine}
    if document_ids:
        for doc_id in document_ids:
            if doc_id not in owned:  # unknown OR someone else's: identical answer, no existence leak
                raise AppError("DOCUMENT_NOT_FOUND", "Document not found.", 404)
            if owned[doc_id].status != "ready":
                raise AppError("DOCUMENT_NOT_READY", "That document is not ready yet.", 409)
        scope = document_ids
    else:
        scope = [d.id for d in mine if d.status == "ready"]
    if not scope:
        return _refusal("no_documents")

    # 2. Retrieval (query embedding -> tenant-filtered vector search -> similarity threshold)
    try:
        result = await services.retriever.retrieve(question, user_id=user.id, document_ids=scope,
                                                   top_k=s.top_k, threshold=s.similarity_threshold)
    except UpstreamError as exc:
        log_event(log, "embedding_request_failed", level=logging.ERROR, kind=exc.kind, status=exc.status)
        raise upstream_to_app_error(exc, "embedding") from None
    except VectorStoreError:
        raise AppError("INDEX_UNAVAILABLE", "The document index is temporarily unavailable. Please try again.", 503) from None

    # 3. Context validation: too little relevant context => refuse WITHOUT calling the LLM.
    context = build_context(result.chunks, s.max_context_chars)
    if not context:
        log_event(log, "query_low_relevance", best_score=round(result.best_score, 3))
        return _refusal("low_relevance")
    flagged = [c.chunk.chunk_id for c in context if c.flagged]
    if flagged:
        log_event(log, "possible_prompt_injection_in_document", level=logging.WARNING, chunk_ids=flagged)

    # 4. Generation (strictly grounded) + 5. server-side citation building
    try:
        generated = await services.generator.generate(question, context)
    except UpstreamError as exc:
        log_event(log, "llm_request_failed", level=logging.ERROR, kind=exc.kind, status=exc.status, provider=exc.provider)
        raise upstream_to_app_error(exc, "AI") from None

    if not generated.used:
        return _refusal(generated.reason or "unsupported")
    return QueryResponse(answer=generated.answer, answered=True, grounding=generated.grounding,
                         sources=[_source(c) for c in generated.used])
