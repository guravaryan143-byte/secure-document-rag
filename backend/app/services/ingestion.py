"""Upload -> validate -> extract (synchronous, so bad files fail immediately) ->
chunk -> embed -> store (background, with a visible 'processing' status).

Failure isolation: each document is processed in its own try/except. One bad file marks only
that document 'failed'; it never affects other documents or crashes the server.
"""
from __future__ import annotations

import asyncio
import logging

from fastapi import UploadFile

from ..models.schemas import DocumentOut
from ..rag.loader import PageText, load_document
from ..rag.splitter import split_pages
from ..utils.aio import run_sync
from ..utils.errors import AppError, UpstreamError, VectorStoreError
from ..utils.files import stream_to_temp, validate_content, validate_filename
from ..utils.logging import log_event
from .container import Services
from .db import DocumentRecord, User

log = logging.getLogger("rag.ingestion")


def to_document_out(doc: DocumentRecord) -> DocumentOut:
    return DocumentOut(id=doc.id, filename=doc.filename, file_type=doc.file_type, status=doc.status, error=doc.error,  # type: ignore[arg-type]
                       pages=doc.pages, chunks=doc.chunks, size_bytes=doc.size_bytes, created_at=doc.created_at)


async def accept_upload(services: Services, user: User, upload: UploadFile) -> tuple[DocumentRecord, list[PageText]]:
    s = services.settings
    kind, display_name = validate_filename(upload.filename)
    if await run_sync(services.db.count_documents, user.id) >= s.max_documents_per_user:
        raise AppError("DOCUMENT_LIMIT", f"You can store up to {s.max_documents_per_user} documents. Delete one to upload another.", 409)

    tmp = None
    try:
        tmp, size = await stream_to_temp(upload, s.tmp_upload_path, s.max_upload_bytes)
        await run_sync(validate_content, tmp, kind, upload.content_type)
        try:
            pages = await asyncio.wait_for(
                run_sync(load_document, tmp, kind, max_pages=s.max_pdf_pages, max_chars=s.max_extracted_chars),
                timeout=s.extraction_timeout_seconds,
            )
        except asyncio.TimeoutError:
            raise AppError("EXTRACTION_TIMEOUT", "Reading this file took too long. Try a smaller or simpler file.", 422) from None
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)  # temp file never outlives the request

    page_count = len(pages) if kind == "pdf" else None
    doc = await run_sync(services.db.create_document, user_id=user.id, filename=display_name, file_type=kind,
                         size_bytes=size, pages=page_count)
    log_event(log, "document_uploaded", document_id=doc.id, user_id=user.id, file_type=kind, size_bytes=size, pages=page_count)
    return doc, pages


def _safe_failure_message(exc: Exception) -> str:
    if isinstance(exc, AppError):
        return exc.message
    if isinstance(exc, UpstreamError):
        return "The embedding service was unavailable. Delete this document and upload it again in a moment."
    if isinstance(exc, VectorStoreError):
        return "The document index is temporarily unavailable. Delete this document and upload it again."
    return "Processing failed unexpectedly. Please try uploading the file again."


async def index_document(services: Services, doc: DocumentRecord, pages: list[PageText]) -> None:
    s = services.settings
    log_event(log, "document_processing_started", document_id=doc.id, user_id=doc.user_id)
    try:
        async with services.index_semaphore:
            chunks = await run_sync(split_pages, pages, document_id=doc.id, user_id=doc.user_id, filename=doc.filename,
                                    chunk_size=s.chunk_size, chunk_overlap=s.chunk_overlap)
            if not chunks:
                raise AppError("NO_USABLE_TEXT", "No usable text was found in this file.", 422)
            embeddings = await services.embedder.embed_documents([c.text for c in chunks])  # once per document, never per query
            await run_sync(services.vectors.add_chunks, chunks, embeddings)
        if not await run_sync(services.db.document_exists, doc.id, user_id=doc.user_id):  # deleted while we were indexing
            await run_sync(services.vectors.delete_document, doc.user_id, doc.id)
            return
        await run_sync(services.db.update_document, doc.id, status="ready", chunks=len(chunks), user_id=doc.user_id)
        log_event(log, "document_processing_completed", document_id=doc.id, user_id=doc.user_id, chunks=len(chunks))
    except Exception as exc:
        log_event(log, "document_processing_failed", level=logging.ERROR, document_id=doc.id, user_id=doc.user_id,
                  error_type=type(exc).__name__, kind=getattr(exc, "kind", None))
        log.debug("processing failure detail", exc_info=True)
        try:
            await run_sync(services.vectors.delete_document, doc.user_id, doc.id)  # drop partial vectors
        except Exception:
            pass
        try:
            await run_sync(services.db.update_document, doc.id, status="failed", error=_safe_failure_message(exc), user_id=doc.user_id)
        except Exception:
            log.exception("could_not_record_failure")
