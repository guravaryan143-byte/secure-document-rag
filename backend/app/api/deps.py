from __future__ import annotations

from typing import Callable

from fastapi import Depends, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from ..security.rate_limit import client_ip
from ..security.tokens import decode_access_token
from ..services.container import Services
from ..services.db import User
from ..utils.aio import run_sync
from ..utils.errors import AppError

_bearer = HTTPBearer(auto_error=False, description="JWT from /api/auth/login")


def get_services(request: Request) -> Services:
    return request.app.state.services


async def current_user(
    request: Request, creds: HTTPAuthorizationCredentials | None = Depends(_bearer)
) -> User:
    """Authenticates EVERY protected request server-side; the user id comes only from the verified token."""
    services = get_services(request)
    if creds is None or not creds.credentials:
        raise AppError("UNAUTHENTICATED", "Sign in to continue.", 401, headers={"WWW-Authenticate": "Bearer"})
    user_id = decode_access_token(creds.credentials, services.settings)
    user = await run_sync(services.db.get_user_by_id, user_id)
    if user is None:
        raise AppError("UNAUTHENTICATED", "Sign in to continue.", 401, headers={"WWW-Authenticate": "Bearer"})
    return user


def ip_limit(scope: str) -> Callable:
    async def dependency(request: Request) -> None:
        services = get_services(request)
        limit = getattr(services.settings, f"rate_limit_{scope}_per_minute")
        services.limiter.enforce(f"{scope}:ip:{client_ip(request.scope, services.settings.trusted_proxy_count)}", limit)
    return dependency


def user_limit(scope: str) -> Callable:
    async def dependency(request: Request, user: User = Depends(current_user)) -> None:
        services = get_services(request)
        limit = getattr(services.settings, f"rate_limit_{scope}_per_minute")
        services.limiter.enforce(f"{scope}:user:{user.id}", limit)
    return dependency
