"""Recursive chunking. Each page is split on its own, so every chunk maps to exactly one
page and the page number in its metadata is always correct."""
from __future__ import annotations

import uuid
from dataclasses import dataclass

from langchain_text_splitters import RecursiveCharacterTextSplitter

from .loader import PageText

MIN_CHUNK_CHARS = 20  # drops stray page numbers / headers that carry no meaning


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    document_id: str
    user_id: str
    filename: str
    page_number: int
    chunk_index: int
    text: str

    def metadata(self) -> dict:
        """Metadata stored next to the vector. user_id enables hard tenant filtering at query time."""
        return {
            "user_id": self.user_id,
            "document_id": self.document_id,
            "filename": self.filename,
            "page_number": self.page_number,
            "chunk_id": self.chunk_id,
            "chunk_index": self.chunk_index,
        }


def split_pages(
    pages: list[PageText], *, document_id: str, user_id: str, filename: str, chunk_size: int, chunk_overlap: int
) -> list[Chunk]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )
    chunks: list[Chunk] = []
    for page in pages:
        for piece in splitter.split_text(page.text):
            piece = piece.strip()
            if len(piece) < MIN_CHUNK_CHARS:
                continue
            chunks.append(
                Chunk(
                    chunk_id=str(uuid.uuid4()),
                    document_id=document_id,
                    user_id=user_id,
                    filename=filename,
                    page_number=page.page_number,
                    chunk_index=len(chunks),
                    text=piece,
                )
            )
    return chunks
