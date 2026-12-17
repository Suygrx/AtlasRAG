"""Shared asyncio runtime for synchronous Celery task functions."""

from __future__ import annotations

import asyncio
from collections.abc import Coroutine
from typing import Any

_worker_loop: asyncio.AbstractEventLoop | None = None


def run_async(coro: Coroutine[Any, Any, Any]) -> Any:
    """Run coroutines on one loop because asyncpg connections are loop-bound."""
    global _worker_loop
    if _worker_loop is None or _worker_loop.is_closed():
        _worker_loop = asyncio.new_event_loop()
        asyncio.set_event_loop(_worker_loop)
    return _worker_loop.run_until_complete(coro)
