"""HTTP helper for calling AI providers: bounded timeouts, retries ONLY for transient failures."""
from __future__ import annotations

import asyncio
import logging
import random

import httpx

from .errors import UpstreamError
from .logging import log_event

log = logging.getLogger("rag.upstream")

BACKOFF_BASE_SECONDS = 0.5  # tests set this to 0
_RETRYABLE_STATUS = {408, 429, 500, 502, 503, 504}


def _kind_for_status(status: int) -> str:
    if status in (401, 403):
        return "auth"
    if status == 429:
        return "rate_limited"
    if status >= 500 or status == 408:
        return "unavailable"
    return "bad_request"


async def post_json(
    client: httpx.AsyncClient,
    url: str,
    *,
    headers: dict[str, str],
    payload: dict,
    timeout: float,
    max_retries: int,
    provider: str,
) -> dict:
    attempt = 0
    while True:
        retry_after = 0.0
        try:
            resp = await client.post(url, headers=headers, json=payload, timeout=timeout)
        except httpx.TimeoutException:
            err, retryable = UpstreamError("timeout", provider=provider), True
        except httpx.HTTPError:
            err, retryable = UpstreamError("unavailable", provider=provider), True
        else:
            if resp.status_code < 300:
                try:
                    return resp.json()
                except ValueError:
                    raise UpstreamError("bad_response", resp.status_code, provider) from None
            err = UpstreamError(_kind_for_status(resp.status_code), resp.status_code, provider)
            retryable = resp.status_code in _RETRYABLE_STATUS
            try:
                retry_after = min(float(resp.headers.get("retry-after", 0)), 5.0)
            except ValueError:
                retry_after = 0.0
            # Status + a short excerpt only; the redaction filter scrubs anything key-like.
            log_event(log, "upstream_http_error", level=logging.WARNING, provider=provider,
                      status=resp.status_code, body_excerpt=resp.text[:200])

        if not retryable or attempt >= max_retries:
            raise err
        delay = max(retry_after, BACKOFF_BASE_SECONDS * (2 ** attempt) + random.uniform(0, BACKOFF_BASE_SECONDS / 4))
        attempt += 1
        log_event(log, "upstream_retry", level=logging.WARNING, provider=provider, attempt=attempt, kind=err.kind)
        await asyncio.sleep(delay)
