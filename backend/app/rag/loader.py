"""Text extraction. Uploaded files are untrusted: they are parsed, never executed or rendered.

Page numbers are the PDF's physical page index (1-based) taken from pypdf, so
citations always come from document structure, never from the model.
Plain-text files have no pages; they use page_number 0 ("not applicable").
"""
from __future__ import annotations

import logging
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

from ..utils.errors import AppError
from ..utils.logging import log_event

log = logging.getLogger("rag.loader")


@dataclass(frozen=True)
class PageText:
    page_number: int  # 1-based for PDFs, 0 for plain text
    text: str


def normalize_text(text: str) -> str:
    """Drop NULs and control/format characters (incl. zero-width tricks) and tidy whitespace."""
    text = text.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
    text = "".join(ch for ch in text if ch in "\n\t" or unicodedata.category(ch)[0] != "C")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" ?\n ?", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def load_document(path: Path, kind: str, *, max_pages: int, max_chars: int) -> list[PageText]:
    return _load_pdf(path, max_pages, max_chars) if kind == "pdf" else _load_text(path, max_chars)


def _load_text(path: Path, max_chars: int) -> list[PageText]:
    text = normalize_text(path.read_bytes().decode("utf-8-sig", errors="replace"))
    if not text:
        raise AppError("NO_EXTRACTABLE_TEXT", "The file contains no text.", 422)
    if len(text) > max_chars:
        raise AppError("DOCUMENT_TOO_LARGE", "The file contains too much text to process.", 413)
    return [PageText(0, text)]


def _load_pdf(path: Path, max_pages: int, max_chars: int) -> list[PageText]:
    try:
        reader = PdfReader(str(path), strict=False)
        if reader.is_encrypted:
            raise AppError("ENCRYPTED_PDF", "Password-protected PDFs are not supported. Remove the password and try again.", 422)
        page_count = len(reader.pages)
    except AppError:
        raise
    except Exception as exc:  # pypdf raises many different types on corrupt input
        log_event(log, "pdf_unreadable", level=logging.WARNING, error_type=type(exc).__name__)
        raise AppError("INVALID_PDF", "This PDF is corrupted or could not be read.", 422) from None
    if page_count == 0:
        raise AppError("EMPTY_PDF", "This PDF has no pages.", 422)
    if page_count > max_pages:
        raise AppError("PDF_TOO_LONG", f"This PDF has more than the {max_pages}-page limit.", 422)

    pages: list[PageText] = []
    total = 0
    for index in range(page_count):
        try:
            raw = reader.pages[index].extract_text() or ""
        except Exception as exc:
            log_event(log, "pdf_page_failed", level=logging.WARNING, page=index + 1, error_type=type(exc).__name__)
            raw = ""
        text = normalize_text(raw)
        total += len(text)
        if total > max_chars:
            raise AppError("DOCUMENT_TOO_LARGE", "This PDF contains too much text to process.", 413)
        if text:
            pages.append(PageText(index + 1, text))
    if not pages:
        raise AppError(
            "NO_EXTRACTABLE_TEXT",
            "No text could be extracted. This looks like a scanned or image-only PDF; OCR is not supported.",
            422,
        )
    return pages
