from __future__ import annotations

from fastapi import APIRouter, Request

from ..utils.aio import run_sync
from .deps import get_services

router = APIRouter(prefix="/api", tags=["health"])


@router.get("/health")
async def health() -> dict:
    """Liveness probe. Deliberately exposes nothing about configuration or infrastructure."""
    return {"status": "healthy", "service": "rag-api"}


@router.get("/health/ready")
async def ready(request: Request) -> dict:
    """Readiness probe: checks dependencies and reports only ok/unavailable per component."""
    services = get_services(request)
    checks = {}
    for name, fn in (("database", services.db.ping), ("vector_store", services.vectors.count)):
        try:
            await run_sync(fn)
            checks[name] = "ok"
        except Exception:
            checks[name] = "unavailable"
    return {"status": "ready" if all(v == "ok" for v in checks.values()) else "degraded", "service": "rag-api", "checks": checks}


@router.get("/health/configuration")
async def configuration(request: Request) -> dict:
    """Report safe configuration status without exposing variable names beyond provider identities."""
    settings = request.app.state.settings
    return {
        "database": "configured" if settings.is_postgres else "not_configured",
        "llm": "configured" if settings.llm_model and settings.llm_api_key.get_secret_value() else "not_configured",
        "embedding": (
            "configured"
            if settings.embedding_provider == "local"
            or (settings.embedding_model and settings.effective_embedding_api_key.get_secret_value())
            else "not_configured"
        ),
        "provider": {
            "llm": settings.llm_provider,
            "embedding": settings.embedding_provider,
        },
    }
