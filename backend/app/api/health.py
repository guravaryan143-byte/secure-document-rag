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
