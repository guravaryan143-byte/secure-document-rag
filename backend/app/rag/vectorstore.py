"""ChromaDB wrapper with mandatory tenant filtering.

Every read/delete is scoped by user_id (always taken from the verified JWT, never from the
request body). There is deliberately NO method that searches without a user_id.
Embeddings are supplied explicitly: Chroma's built-in embedding function (which downloads a
model) is never used, so vectors are generated exactly once, at ingestion time.
"""
from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import chromadb
from chromadb.config import Settings as ChromaSettings

from ..utils.errors import VectorStoreError
from ..utils.logging import log_event
from .splitter import Chunk

log = logging.getLogger("rag.vectorstore")
COLLECTION = "document_chunks"
_BATCH = 500


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: str
    document_id: str
    user_id: str
    filename: str
    page_number: int
    chunk_index: int
    text: str
    score: float  # cosine similarity, 1.0 = identical direction


class VectorIndex(Protocol):
    """Contract for tenant-scoped vector indexing and similarity search."""

    def add_chunks(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None: ...
    def delete_document(self, user_id: str, document_id: str) -> None: ...
    def query(
        self, embedding: list[float], *, user_id: str, document_ids: list[str] | None, top_k: int
    ) -> list[RetrievedChunk]: ...
    def list_chunk_locations(self, user_id: str, document_id: str) -> list[tuple[int, int, str]]: ...
    def count(self) -> int: ...
    def close(self) -> None: ...


class VectorStore:
    def __init__(self, persist_dir: Path, embedding_fingerprint: str) -> None:
        persist_dir.mkdir(parents=True, exist_ok=True)
        try:
            self._client = chromadb.PersistentClient(
                path=str(persist_dir), settings=ChromaSettings(anonymized_telemetry=False, allow_reset=False)
            )
            self._col = self._client.get_or_create_collection(
                COLLECTION,
                configuration={"hnsw": {"space": "cosine"}},
                metadata={"embedding_fingerprint": embedding_fingerprint},
                embedding_function=None,
            )
        except Exception as exc:
            raise VectorStoreError("could not open vector database") from exc
        stored = (self._col.metadata or {}).get("embedding_fingerprint")
        if stored and stored != embedding_fingerprint:
            raise VectorStoreError(
                "The vector database was built with a different embedding model/provider. "
                "Use a new DATA_DIR (or delete the old index) and re-upload documents."
            )
        self._write_lock = threading.Lock()

    # -- writes ------------------------------------------------------------------
    def add_chunks(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        if len(chunks) != len(embeddings):
            raise VectorStoreError("chunk/embedding count mismatch")
        try:
            with self._write_lock:
                for i in range(0, len(chunks), _BATCH):
                    part = chunks[i : i + _BATCH]
                    self._col.add(
                        ids=[c.chunk_id for c in part],
                        embeddings=embeddings[i : i + _BATCH],
                        documents=[c.text for c in part],
                        metadatas=[c.metadata() for c in part],
                    )
        except Exception as exc:
            log_event(log, "vector_write_failed", level=logging.ERROR, error_type=type(exc).__name__)
            raise VectorStoreError("vector write failed") from exc

    def delete_document(self, user_id: str, document_id: str) -> None:
        try:
            with self._write_lock:
                self._col.delete(where={"$and": [{"user_id": user_id}, {"document_id": document_id}]})
        except Exception as exc:
            log_event(log, "vector_delete_failed", level=logging.ERROR, error_type=type(exc).__name__)
            raise VectorStoreError("vector delete failed") from exc

    # -- reads ---------------------------------------------------------------------
    def query(self, embedding: list[float], *, user_id: str, document_ids: list[str] | None, top_k: int) -> list[RetrievedChunk]:
        if not user_id:
            raise VectorStoreError("user_id is required for every search")
        if document_ids is not None and not document_ids:
            return []
        where: dict = {"user_id": user_id}
        if document_ids:
            where = {"$and": [{"user_id": user_id}, {"document_id": {"$in": list(document_ids)}}]}
        try:
            res = self._col.query(query_embeddings=[embedding], n_results=top_k, where=where,
                                  include=["documents", "metadatas", "distances"])
        except Exception as exc:
            log_event(log, "vector_query_failed", level=logging.ERROR, error_type=type(exc).__name__)
            raise VectorStoreError("vector query failed") from exc
        hits: list[RetrievedChunk] = []
        for text, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
            hits.append(RetrievedChunk(
                chunk_id=str(meta["chunk_id"]), document_id=str(meta["document_id"]), user_id=str(meta["user_id"]),
                filename=str(meta["filename"]), page_number=int(meta["page_number"]), chunk_index=int(meta["chunk_index"]),
                text=text, score=max(0.0, min(1.0, 1.0 - float(dist))),
            ))
        hits.sort(key=lambda h: h.score, reverse=True)
        return hits

    def list_chunk_locations(self, user_id: str, document_id: str) -> list[tuple[int, int, str]]:
        """(page_number, chunk_index, chunk_id) for one of the user's documents - no text."""
        try:
            res = self._col.get(where={"$and": [{"user_id": user_id}, {"document_id": document_id}]}, include=["metadatas"])
        except Exception as exc:
            log_event(log, "vector_read_failed", level=logging.ERROR, error_type=type(exc).__name__)
            raise VectorStoreError("vector read failed") from exc
        rows = [(int(m["page_number"]), int(m["chunk_index"]), str(m["chunk_id"])) for m in res["metadatas"]]
        return sorted(rows)

    def count(self) -> int:
        try:
            return self._col.count()
        except Exception as exc:
            raise VectorStoreError("vector count failed") from exc

    def close(self) -> None:
        pass
