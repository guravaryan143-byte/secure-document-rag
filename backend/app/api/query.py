from __future__ import annotations

from fastapi import APIRouter, Depends, Request

from ..models.schemas import QueryRequest, QueryResponse
from ..services import query_service
from ..services.db import User
from .deps import current_user, get_services, user_limit

router = APIRouter(prefix="/api", tags=["query"])


@router.post("/query", response_model=QueryResponse, dependencies=[Depends(user_limit("query"))])
async def query(body: QueryRequest, request: Request, user: User = Depends(current_user)) -> QueryResponse:
    return await query_service.answer_question(get_services(request), user, body.question, body.document_ids)
