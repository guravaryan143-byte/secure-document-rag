"""Pure-ASGI middleware: request IDs + safe 500s, security headers, method allow-list,
request-size limits (enforced while streaming, not just via Content-Length), global rate limit."""
from __future__ import annotations

import logging
import time
import uuid

from starlette.datastructures import Headers, MutableHeaders
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from ..utils.errors import error_payload
from ..utils.logging import log_event, request_id_var
from .rate_limit import SlidingWindowLimiter, client_ip, too_many_requests

log = logging.getLogger("rag.http")

ALLOWED_METHODS = {"GET", "HEAD", "POST", "DELETE", "OPTIONS"}
UPLOAD_PATH = "/api/documents/upload"
_DOC_PATHS = ("/docs", "/redoc", "/openapi.json")

CSP = (
    "default-src 'self'; script-src 'self'; style-src 'self' https://fonts.googleapis.com; "
    "font-src https://fonts.gstatic.com; img-src 'self' data:; connect-src 'self'; "
    "object-src 'none'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'"
)


class SecurityHeadersMiddleware:
    def __init__(self, app: ASGIApp, *, hsts: bool = False) -> None:
        self.app, self.hsts = app, hsts

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        path = scope["path"]

        async def send_wrapper(message: Message) -> None:
            if message["type"] == "http.response.start":
                h = MutableHeaders(scope=message)
                h["X-Content-Type-Options"] = "nosniff"
                h["X-Frame-Options"] = "DENY"
                h["Referrer-Policy"] = "no-referrer"
                h["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
                h["Cross-Origin-Opener-Policy"] = "same-origin"
                if not path.startswith(_DOC_PATHS):  # Swagger UI (dev only) needs a CDN
                    h["Content-Security-Policy"] = CSP
                if path.startswith("/api/"):
                    h["Cache-Control"] = "no-store"
                if self.hsts:
                    h["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
            await send(message)

        await self.app(scope, receive, send_wrapper)


class RequestContextMiddleware:
    """Assigns a server-generated request ID, logs one line per request, and turns any
    unhandled exception into a generic 500 (details go to the server log only)."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        rid = uuid.uuid4().hex[:16]  # never trust a client-supplied ID (log injection)
        token = request_id_var.set(rid)
        started, status = False, 500
        t0 = time.perf_counter()

        async def send_wrapper(message: Message) -> None:
            nonlocal started, status
            if message["type"] == "http.response.start":
                started, status = True, message["status"]
                MutableHeaders(scope=message)["X-Request-ID"] = rid
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        except Exception:
            log.exception("unhandled_exception", extra={"fields": {"method": scope["method"], "path": scope["path"]}})
            if started:
                raise
            status = 500
            resp = JSONResponse(error_payload("INTERNAL_ERROR", "Something went wrong on our side. Please try again.", rid),
                                status_code=500)
            await resp(scope, receive, send_wrapper)
        finally:
            if scope["path"] != "/api/health":
                log_event(log, "request", method=scope["method"], path=scope["path"], status=status,
                          duration_ms=round((time.perf_counter() - t0) * 1000, 1))
            request_id_var.reset(token)


class MethodAllowListMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and scope["method"] not in ALLOWED_METHODS:
            resp = JSONResponse(error_payload("METHOD_NOT_ALLOWED", "This HTTP method is not allowed.", request_id_var.get()),
                                status_code=405, headers={"Allow": ", ".join(sorted(ALLOWED_METHODS))})
            return await resp(scope, receive, send)
        await self.app(scope, receive, send)


class _TooLarge(BaseException):
    """BaseException on purpose: FastAPI turns any Exception raised while reading the body into a generic 400,
    which would hide the 413. BaseException passes straight through to this middleware."""


class BodySizeLimitMiddleware:
    """Rejects oversized bodies both by Content-Length and by counting bytes as they stream in."""

    def __init__(self, app: ASGIApp, *, upload_limit: int, json_limit: int) -> None:
        self.app, self.upload_limit, self.json_limit = app, upload_limit, json_limit

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["method"] in ("GET", "HEAD", "OPTIONS", "DELETE"):
            return await self.app(scope, receive, send)
        limit = self.upload_limit if scope["path"] == UPLOAD_PATH else self.json_limit
        declared = Headers(scope=scope).get("content-length")
        if declared is not None:
            if not declared.isdigit():
                return await self._reject(scope, receive, send, 400, "BAD_REQUEST", "Invalid Content-Length header.")
            if int(declared) > limit:
                return await self._reject(scope, receive, send, 413, "REQUEST_TOO_LARGE", "The request body is too large.")

        total, started = 0, False

        async def limited_receive() -> Message:
            nonlocal total
            message = await receive()
            if message["type"] == "http.request":
                total += len(message.get("body", b""))
                if total > limit:
                    raise _TooLarge()
            return message

        async def tracking_send(message: Message) -> None:
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
            await send(message)

        try:
            await self.app(scope, limited_receive, tracking_send)
        except _TooLarge:
            if started:
                raise
            await self._reject(scope, receive, send, 413, "REQUEST_TOO_LARGE", "The request body is too large.")

    @staticmethod
    async def _reject(scope: Scope, receive: Receive, send: Send, status: int, code: str, message: str) -> None:
        resp = JSONResponse(error_payload(code, message, request_id_var.get()), status_code=status)
        await resp(scope, receive, send)


class GlobalRateLimitMiddleware:
    """Cheap per-IP flood protection for every /api request (route-level limits are stricter)."""

    def __init__(self, app: ASGIApp, *, limiter: SlidingWindowLimiter, per_minute: int, trusted_proxies: int) -> None:
        self.app, self.limiter, self.per_minute, self.trusted = app, limiter, per_minute, trusted_proxies

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and scope["path"].startswith("/api/") and scope["path"] != "/api/health":
            wait = self.limiter.check(f"global:{client_ip(scope, self.trusted)}", self.per_minute)
            if wait:
                err = too_many_requests(wait)
                resp = JSONResponse(error_payload(err.code, err.message, request_id_var.get()),
                                    status_code=429, headers=err.headers)
                return await resp(scope, receive, send)
        await self.app(scope, receive, send)
