"""Pydantic request/response models. Request models reject unknown fields."""
from __future__ import annotations

import re
import unicodedata
from typing import Annotated, Literal

from fastapi import Path
from pydantic import BaseModel, ConfigDict, Field, field_validator

UUID_PATTERN = r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$"
_UUID_RE = re.compile(UUID_PATTERN)
MAX_QUESTION_CHARS = 1000
DocumentIdPath = Annotated[str, Path(pattern=UUID_PATTERN, description="Server-generated document ID")]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ---- auth ---------------------------------------------------------------------
class RegisterRequest(StrictModel):
    username: str = Field(pattern=r"^[A-Za-z0-9_.-]{3,32}$")
    password: str = Field(min_length=10, max_length=128)


class LoginRequest(StrictModel):
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=128)


class UserOut(BaseModel):
    id: str
    username: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: Literal["bearer"] = "bearer"
    expires_in: int
    user: UserOut


# ---- documents ----------------------------------------------------------------
class DocumentOut(BaseModel):
    id: str
    filename: str
    file_type: Literal["pdf", "text"]
    status: Literal["processing", "ready", "failed"]
    error: str | None = None
    pages: int | None = None
    chunks: int = 0
    size_bytes: int
    created_at: str


class DocumentList(BaseModel):
    documents: list[DocumentOut]


class DeleteResponse(BaseModel):
    deleted: bool
    document_id: str


class PageSources(BaseModel):
    page: int | None
    location: str
    chunk_ids: list[str]


class DocumentSources(BaseModel):
    document_id: str
    filename: str
    pages: list[PageSources]


# ---- query ----------------------------------------------------------------------
class QueryRequest(StrictModel):
    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)
    document_ids: list[str] | None = Field(default=None, max_length=20)

    @field_validator("question")
    @classmethod
    def _clean_question(cls, v: str) -> str:
        v = "".join(ch for ch in v if ch in "\n\t" or unicodedata.category(ch)[0] != "C").strip()
        if not v:
            raise ValueError("question must not be empty")
        return v

    @field_validator("document_ids")
    @classmethod
    def _check_ids(cls, v: list[str] | None) -> list[str] | None:
        if v is None:
            return None
        if not all(_UUID_RE.match(i) for i in v):
            raise ValueError("document_ids must be valid document IDs")
        return list(dict.fromkeys(v))


class Source(BaseModel):
    document_id: str
    document: str
    page: int | None  # None for plain-text files (no pages)
    location: str  # "Page 42" or "Section 3" - built from metadata, never by the LLM
    chunk_id: str
    score: float
    snippet: str


class QueryResponse(BaseModel):
    answer: str
    answered: bool
    grounding: Literal["explicit", "inferred", "none"]
    reason: Literal["no_documents", "low_relevance", "unsupported", "unverifiable", "blocked"] | None = None
    sources: list[Source]
