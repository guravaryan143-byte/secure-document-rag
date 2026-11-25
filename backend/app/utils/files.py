"""Upload hardening: filename validation, size-capped streaming, real content checks.

Rules enforced here:
  * the client's filename is NEVER used to build a filesystem path
  * path-traversal / separator / control characters in a filename are rejected outright
  * the stored (display) name is sanitised separately
  * the declared Content-Type is checked but never trusted: magic bytes and decoding decide
  * the file is streamed to a private temp path named by a server-generated UUID
"""
from __future__ import annotations

import os
import re
import unicodedata
import uuid
from pathlib import Path

from fastapi import UploadFile

from .errors import AppError

ALLOWED_EXTENSIONS = {".pdf": "pdf", ".txt": "text"}
ALLOWED_CONTENT_TYPES = {
    "pdf": {"application/pdf", "application/x-pdf", "application/octet-stream"},
    "text": {"text/plain", "application/octet-stream"},
}
_SAFE_STEM_CHARS = re.compile(r"[^\w .()\[\]\-]", re.UNICODE)
# Active-content markers. Heuristic only (they can hide inside compressed object
# streams) - the real protection is that we never execute or render uploads.
_SUSPICIOUS_PDF = re.compile(rb"/(JavaScript|JS|Launch|EmbeddedFile|RichMedia|XFA)\b")
_CHUNK = 64 * 1024


def validate_filename(raw: str | None) -> tuple[str, str]:
    """Return (kind, display_name). Raises AppError for anything suspicious."""
    if not raw or not raw.strip():
        raise AppError("INVALID_FILENAME", "A file name is required.", 400)
    if len(raw) > 255 or "/" in raw or "\\" in raw or ".." in raw or any(ord(c) < 32 or ord(c) == 127 for c in raw):
        raise AppError("INVALID_FILENAME", "The file name contains characters that are not allowed.", 400)
    name = unicodedata.normalize("NFKC", raw).strip()
    stem, ext = os.path.splitext(name)
    ext = ext.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise AppError("UNSUPPORTED_FILE_TYPE", "Only PDF (.pdf) and plain text (.txt) files are supported.", 415)
    stem = _SAFE_STEM_CHARS.sub("", stem)
    stem = re.sub(r"\s+", " ", stem).strip(" .-")[:100] or "document"
    return ALLOWED_EXTENSIONS[ext], f"{stem}{ext}"


async def stream_to_temp(upload: UploadFile, tmp_dir: Path, max_bytes: int) -> tuple[Path, int]:
    """Stream the upload to a private temp file, aborting as soon as the size cap is exceeded."""
    tmp_dir.mkdir(parents=True, exist_ok=True)
    path = tmp_dir / f"{uuid.uuid4().hex}.upload"  # server-generated; no user input in the path
    size = 0
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "wb") as out:
            while chunk := await upload.read(_CHUNK):
                size += len(chunk)
                if size > max_bytes:
                    raise AppError("FILE_TOO_LARGE", f"The file is larger than the {max_bytes / 1048576:g} MB limit.", 413)
                out.write(chunk)
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    return path, size


def validate_content(path: Path, kind: str, content_type: str | None) -> None:
    """Check what the bytes really are, not what the client claims."""
    declared = (content_type or "").split(";")[0].strip().lower()
    if declared and declared not in ALLOWED_CONTENT_TYPES[kind]:
        raise AppError("UNSUPPORTED_FILE_TYPE", "The file type does not match a supported format.", 415)
    data = path.read_bytes()  # bounded by MAX_UPLOAD_MB
    if not data:
        raise AppError("EMPTY_FILE", "The file is empty.", 422)
    if kind == "pdf":
        if not data.startswith(b"%PDF-"):
            raise AppError("INVALID_FILE", "This file is not a valid PDF.", 422)
        if _SUSPICIOUS_PDF.search(data):
            raise AppError("SUSPICIOUS_FILE", "This PDF contains active content (scripts or launch actions) and was rejected.", 422)
    else:
        if b"\x00" in data:
            raise AppError("INVALID_FILE", "This file does not look like plain text.", 422)
        try:
            data.decode("utf-8-sig")
        except UnicodeDecodeError:
            raise AppError("INVALID_FILE", "Text files must be UTF-8 encoded.", 422) from None
