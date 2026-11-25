from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, Request

from ..models.schemas import LoginRequest, RegisterRequest, TokenResponse, UserOut
from ..security.passwords import DUMMY_HASH, hash_password, verify_password
from ..security.rate_limit import client_ip
from ..security.tokens import create_access_token
from ..services.db import User, UsernameTaken
from ..utils.aio import run_sync
from ..utils.errors import AppError
from ..utils.logging import log_event
from .deps import current_user, get_services, ip_limit

router = APIRouter(prefix="/api/auth", tags=["auth"])
log = logging.getLogger("rag.auth")


def _token_response(user: User, services) -> TokenResponse:
    token, ttl = create_access_token(user.id, services.settings)
    return TokenResponse(access_token=token, expires_in=ttl, user=UserOut(id=user.id, username=user.username))


@router.post("/register", response_model=TokenResponse, status_code=201, dependencies=[Depends(ip_limit("auth"))])
async def register(body: RegisterRequest, request: Request) -> TokenResponse:
    services = get_services(request)
    if not services.settings.allow_registration:
        raise AppError("REGISTRATION_CLOSED", "New sign-ups are currently closed.", 403)
    pw_hash = await run_sync(hash_password, body.password)
    try:
        user = await run_sync(services.db.create_user, body.username, pw_hash)
    except UsernameTaken:
        raise AppError("USERNAME_TAKEN", "That username is already taken.", 409) from None
    log_event(log, "user_registered", user_id=user.id)
    return _token_response(user, services)


@router.post("/login", response_model=TokenResponse, dependencies=[Depends(ip_limit("auth"))])
async def login(body: LoginRequest, request: Request) -> TokenResponse:
    services = get_services(request)
    ip = client_ip(request.scope, services.settings.trusted_proxy_count)
    keys = (f"user:{body.username.lower()}", f"ip:{ip}")
    services.login_failures.ensure_allowed(*keys)  # lockout after repeated failures
    user = await run_sync(services.db.get_user_by_username, body.username)
    ok = await run_sync(verify_password, body.password, user.password_hash if user else DUMMY_HASH)  # constant-ish time
    if not user or not ok:
        services.login_failures.record_failure(*keys)
        log_event(log, "login_failed", level=logging.WARNING)
        raise AppError("INVALID_CREDENTIALS", "Incorrect username or password.", 401)
    services.login_failures.reset(keys[0])
    return _token_response(user, services)


@router.get("/me", response_model=UserOut)
async def me(user: User = Depends(current_user)) -> UserOut:
    return UserOut(id=user.id, username=user.username)
