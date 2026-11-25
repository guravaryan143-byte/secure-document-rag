from __future__ import annotations

import asyncio
from typing import Callable, TypeVar

T = TypeVar("T")


async def run_sync(fn: Callable[..., T], *args, **kwargs) -> T:
    """Run blocking work (SQLite, Chroma, PDF parsing) in a worker thread so the event loop stays free."""
    return await asyncio.to_thread(fn, *args, **kwargs)
