from __future__ import annotations

from fastapi import APIRouter, BackgroundTasks, Depends, File, Query, Request, UploadFile

from ..models.schemas import DeleteResponse, DocumentIdPath, DocumentList, DocumentOut, DocumentSources, PageSources
from ..services import ingestion
from ..services.db import DocumentRecord, User
from ..services.query_service import location_label
from ..utils.aio import run_sync
from ..utils.errors import AppError, VectorStoreError
from .deps import current_user, get_services, user_limit

router = APIRouter(prefix="/api/documents", tags=["documents"])


async def _owned_document(request: Request, user: User, document_id: str) -> DocumentRecord:
    """Authorisation check used by every document operation. Missing and foreign IDs look identical."""
    doc = await run_sync(get_services(request).db.get_document, user.id, document_id)
    if doc is None:
        raise AppError("DOCUMENT_NOT_FOUND", "Document not found.", 404)
    return doc


@router.post("/upload", response_model=DocumentOut, status_code=202, dependencies=[Depends(user_limit("upload"))])
async def upload_document(request: Request, background: BackgroundTasks, file: UploadFile = File(...),
                          user: User = Depends(current_user)) -> DocumentOut:
    services = get_services(request)
    doc, pages = await ingestion.accept_upload(services, user, file)
    background.add_task(ingestion.index_document, services, doc, pages)
    return ingestion.to_document_out(doc)


@router.get("", response_model=DocumentList)
async def list_documents(request: Request, user: User = Depends(current_user)) -> DocumentList:
    docs = await run_sync(get_services(request).db.list_documents, user.id)
    return DocumentList(documents=[ingestion.to_document_out(d) for d in docs])


@router.delete("/{document_id}", response_model=DeleteResponse)
async def delete_document(document_id: DocumentIdPath, request: Request, user: User = Depends(current_user)) -> DeleteResponse:
    services = get_services(request)
    await _owned_document(request, user, document_id)
    try:
        await run_sync(services.vectors.delete_document, user.id, document_id)
    except VectorStoreError:
        raise AppError("INDEX_UNAVAILABLE", "The document index is temporarily unavailable. Please try again.", 503) from None
    await run_sync(services.db.delete_document, user.id, document_id)
    return DeleteResponse(deleted=True, document_id=document_id)


@router.get("/{document_id}/sources", response_model=DocumentSources)
async def document_sources(document_id: DocumentIdPath, request: Request, user: User = Depends(current_user),
                           limit: int = Query(200, ge=1, le=1000)) -> DocumentSources:
    """Which pages/chunks of this document are indexed (and therefore citable)."""
    services = get_services(request)
    doc = await _owned_document(request, user, document_id)
    try:
        rows = await run_sync(services.vectors.list_chunk_locations, user.id, document_id)
    except VectorStoreError:
        raise AppError("INDEX_UNAVAILABLE", "The document index is temporarily unavailable. Please try again.", 503) from None
    pages: dict[int, PageSources] = {}
    for page, chunk_index, chunk_id in rows[:limit]:
        entry = pages.setdefault(page, PageSources(page=page or None, location=location_label(page, chunk_index) if page else "Full text",
                                                   chunk_ids=[]))
        entry.chunk_ids.append(chunk_id)
    return DocumentSources(document_id=doc.id, filename=doc.filename, pages=list(pages.values()))
