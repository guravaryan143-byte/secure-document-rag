"""JWT access tokens: fixed algorithm, mandatory expiry, issuer/audience pinned."""
from __future__ import annotations

import time
import uuid

import jwt

from ..config import Settings
from ..utils.errors import AppError

ALGORITHM = "HS256"
ISSUER = "secure-document-rag"
AUDIENCE = "secure-document-rag-api"


def create_access_token(user_id: str, settings: Settings) -> tuple[str, int]:
    now = int(time.time())
    ttl = settings.jwt_expire_minutes * 60
    claims = {"sub": user_id, "iat": now, "exp": now + ttl, "iss": ISSUER, "aud": AUDIENCE, "jti": uuid.uuid4().hex}
    return jwt.encode(claims, settings.jwt_secret.get_secret_value(), algorithm=ALGORITHM), ttl


def decode_access_token(token: str, settings: Settings) -> str:
    try:
        claims = jwt.decode(
            token,
            settings.jwt_secret.get_secret_value(),
            algorithms=[ALGORITHM],  # pinned: rejects alg=none and algorithm-confusion attacks
            audience=AUDIENCE,
            issuer=ISSUER,
            options={"require": ["exp", "iat", "sub", "aud", "iss"]},
        )
    except jwt.ExpiredSignatureError:
        raise AppError("TOKEN_EXPIRED", "Your session has expired. Please sign in again.", 401,
                       headers={"WWW-Authenticate": "Bearer"}) from None
    except jwt.PyJWTError:
        raise AppError("UNAUTHENTICATED", "Sign in to continue.", 401, headers={"WWW-Authenticate": "Bearer"}) from None
    return str(claims["sub"])
