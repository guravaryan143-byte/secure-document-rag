"""In-memory sliding-window rate limiting and login-failure tracking.

Good for a single process. Behind multiple instances, move this state to Redis
(see README "Limitations") - the interface below is deliberately tiny.
"""
from __future__ import annotations

import threading
import time
from collections import deque

from starlette.datastructures import Headers

from ..utils.errors import AppError


def client_ip(scope: dict, trusted_proxies: int = 0) -> str:
    """Resolve the caller's IP. X-Forwarded-For is only honoured when proxies are declared trusted."""
    if trusted_proxies > 0:
        forwarded = Headers(scope=scope).get("x-forwarded-for")
        if forwarded:
            parts = [p.strip() for p in forwarded.split(",") if p.strip()]
            if len(parts) >= trusted_proxies:
                return parts[-trusted_proxies]
    client = scope.get("client")
    return client[0] if client else "unknown"


class SlidingWindowLimiter:
    def __init__(self) -> None:
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def check(self, key: str, limit: int, window_seconds: float = 60.0) -> float:
        """Record a hit. Returns 0 if allowed, else the seconds until the caller may retry."""
        now = time.monotonic()
        with self._lock:
            if len(self._hits) > 20_000:  # bound memory under key-flooding
                self._purge(now)
            hits = self._hits.setdefault(key, deque())
            while hits and now - hits[0] >= window_seconds:
                hits.popleft()
            if len(hits) >= limit:
                return max(0.1, window_seconds - (now - hits[0]))
            hits.append(now)
            return 0.0

    def _purge(self, now: float) -> None:
        for key in [k for k, v in self._hits.items() if not v or now - v[-1] > 3600]:
            del self._hits[key]

    def enforce(self, key: str, limit: int, window_seconds: float = 60.0) -> None:
        wait = self.check(key, limit, window_seconds)
        if wait:
            raise too_many_requests(wait)


def too_many_requests(wait: float) -> AppError:
    retry = str(int(wait) + 1)
    return AppError("RATE_LIMITED", "Too many requests. Please slow down and try again shortly.", 429,
                    headers={"Retry-After": retry})


class FailureTracker:
    """Counts failed logins per key (username and IP) to slow down password guessing."""

    def __init__(self, max_failures: int, window_seconds: int) -> None:
        self.max_failures, self.window = max_failures, window_seconds
        self._fails: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def _recent(self, key: str, now: float) -> deque[float]:
        fails = self._fails.setdefault(key, deque())
        while fails and now - fails[0] >= self.window:
            fails.popleft()
        return fails

    def ensure_allowed(self, *keys: str) -> None:
        now = time.monotonic()
        with self._lock:
            for key in keys:
                fails = self._recent(key, now)
                if len(fails) >= self.max_failures:
                    raise too_many_requests(self.window - (now - fails[0]))

    def record_failure(self, *keys: str) -> None:
        now = time.monotonic()
        with self._lock:
            if len(self._fails) > 20_000:
                self._fails = {k: v for k, v in self._fails.items() if v and now - v[-1] < self.window}
            for key in keys:
                self._recent(key, now).append(now)

    def reset(self, *keys: str) -> None:
        with self._lock:
            for key in keys:
                self._fails.pop(key, None)
