"""Error types. AppError is safe to show to users; everything else is logged server-side only."""
from __future__ import annotations


class AppError(Exception):
    """An error whose code and message are safe to return to API clients."""

    def __init__(self, code: str, message: str, status_code: int = 400, *, headers: dict[str, str] | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code
        self.headers = headers or {}


class UpstreamError(Exception):
    """A failure talking to an external AI provider (LLM / embeddings). Never shown verbatim to users."""

    def __init__(self, kind: str, status: int | None = None, provider: str = ""):
        super().__init__(f"{provider or 'upstream'} error: {kind}" + (f" (HTTP {status})" if status else ""))
        self.kind = kind  # timeout | unavailable | rate_limited | auth | bad_request | bad_response
        self.status = status
        self.provider = provider


class VectorStoreError(Exception):
    """The vector database failed. Detailed cause is logged, never returned."""


class DatabaseError(Exception):
    """The relational database failed. Detailed cause is logged, never returned."""


def upstream_to_app_error(exc: UpstreamError, service: str = "AI") -> AppError:
    """Map a provider failure onto a safe, user-facing error."""
    if exc.kind == "timeout":
        return AppError("UPSTREAM_TIMEOUT", f"The {service} service took too long to respond. Please try again.", 504)
    if exc.kind == "rate_limited":
        return AppError("UPSTREAM_BUSY", f"The {service} service is busy right now. Please try again shortly.", 503)
    if exc.kind == "auth":
        return AppError(
            "UPSTREAM_ERROR",
            f"The {service} service rejected authentication. Check the server API key configuration.",
            502,
        )
    if exc.kind == "bad_response":
        return AppError(
            "UPSTREAM_ERROR",
            f"The {service} service returned an unexpected response. Please try again.",
            502,
        )
    return AppError("UPSTREAM_ERROR", f"The {service} service is temporarily unavailable. Please try again later.", 502)


def error_payload(code: str, message: str, request_id: str | None = None, details: list | None = None) -> dict:
    body: dict = {"code": code, "message": message}
    if request_id:
        body["request_id"] = request_id
    if details:
        body["details"] = details
    return {"error": body}
