"""FastAPI application factory."""
from __future__ import annotations

import logging
import secrets
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import SecretStr
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .api.router import api_router
from .config import Settings, load_settings
from .rag.embeddings import Embedder
from .rag.llm import LLMClient
from .security.middleware import (BodySizeLimitMiddleware, GlobalRateLimitMiddleware, MethodAllowListMiddleware,
                                  RequestContextMiddleware, SecurityHeadersMiddleware)
from .services.container import Services, build_services
from .utils.aio import run_sync
from .utils.errors import AppError, DatabaseError, VectorStoreError, error_payload
from .utils.logging import request_id_var, setup_logging

log = logging.getLogger("rag.app")


def create_app(settings: Settings | None = None, *, llm: LLMClient | None = None, embedder: Embedder | None = None) -> FastAPI:
    settings = settings or load_settings()
    setup_logging(settings.log_level)
    if not settings.jwt_secret.get_secret_value() and not settings.is_production:
        # Dev convenience only: sessions end when the server restarts. Production refuses to start without a secret.
        settings = settings.model_copy(update={"jwt_secret": SecretStr(secrets.token_urlsafe(48))})
        log.warning("jwt_secret_not_set_using_ephemeral_dev_secret")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        services = build_services(settings, llm=llm, embedder=embedder)  # fails fast on bad/missing configuration
        app.state.services = services
        log.info("startup_complete", extra={"fields": {"env": settings.app_env, "llm_provider": settings.llm_provider,
                                                       "embedding_provider": settings.embedding_provider}})
        try:
            yield
        finally:
            await services.http.aclose()
            await run_sync(services.close)

    docs = None if settings.is_production else "/docs"
    app = FastAPI(title="Secure Document RAG", version="1.0.0", lifespan=lifespan, docs_url=docs, redoc_url=None,
                  openapi_url=None if settings.is_production else "/openapi.json")
    app.state.settings = settings

    # ---- consistent, safe error responses ---------------------------------------------
    @app.exception_handler(AppError)
    async def app_error_handler(_: Request, exc: AppError) -> JSONResponse:
        return JSONResponse(error_payload(exc.code, exc.message, request_id_var.get()), status_code=exc.status_code, headers=exc.headers)

    @app.exception_handler(RequestValidationError)
    async def validation_handler(_: Request, exc: RequestValidationError) -> JSONResponse:
        # Field + message only. Never echo submitted values (they may contain passwords or document text).
        details = [{"field": ".".join(str(p) for p in e["loc"] if p != "body"), "message": e["msg"]} for e in exc.errors()]
        return JSONResponse(error_payload("VALIDATION_ERROR", "The request was not valid.", request_id_var.get(), details), status_code=422)

    @app.exception_handler(DatabaseError)
    async def database_error_handler(_: Request, __: DatabaseError) -> JSONResponse:
        return JSONResponse(
            error_payload("DATABASE_UNAVAILABLE", "The database is temporarily unavailable. Please try again.", request_id_var.get()),
            status_code=503,
        )

    @app.exception_handler(VectorStoreError)
    async def vector_error_handler(_: Request, __: VectorStoreError) -> JSONResponse:
        return JSONResponse(
            error_payload("INDEX_UNAVAILABLE", "The document index is temporarily unavailable. Please try again.", request_id_var.get()),
            status_code=503,
        )

    @app.exception_handler(StarletteHTTPException)
    async def http_exception_handler(_: Request, exc: StarletteHTTPException) -> JSONResponse:
        messages = {404: "Not found.", 405: "This HTTP method is not allowed here."}
        return JSONResponse(error_payload(f"HTTP_{exc.status_code}", messages.get(exc.status_code, "Request failed."), request_id_var.get()),
                            status_code=exc.status_code, headers=getattr(exc, "headers", None))

    # ---- middleware (last added = outermost) --------------------------------------------
    app.add_middleware(BodySizeLimitMiddleware, upload_limit=settings.max_upload_bytes + 64 * 1024, json_limit=settings.max_json_body_bytes)
    app.add_middleware(GlobalRateLimitMiddleware, limiter=_LimiterProxy(app), per_minute=settings.rate_limit_default_per_minute,
                       trusted_proxies=settings.trusted_proxy_count)
    app.add_middleware(MethodAllowListMiddleware)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=settings.allowed_host_list or ["localhost"])
    app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origin_list, allow_credentials=False,
                       allow_methods=["GET", "POST", "DELETE", "OPTIONS"], allow_headers=["Authorization", "Content-Type"],
                       max_age=600)
    app.add_middleware(RequestContextMiddleware)
    app.add_middleware(SecurityHeadersMiddleware, hsts=settings.is_production)

    app.include_router(api_router)
    frontend = settings.frontend_path
    if frontend.is_dir():  # same-origin hosting of the UI (no CORS needed); uploads live elsewhere
        app.mount("/", StaticFiles(directory=str(frontend), html=True), name="frontend")
    return app


class _LimiterProxy:
    """The global rate-limit middleware is created before lifespan builds Services; resolve lazily."""

    def __init__(self, app: FastAPI) -> None:
        self._app = app

    def check(self, key: str, limit: int, window_seconds: float = 60.0) -> float:
        services: Services | None = getattr(self._app.state, "services", None)
        return services.limiter.check(key, limit, window_seconds) if services else 0.0


app = create_app()
