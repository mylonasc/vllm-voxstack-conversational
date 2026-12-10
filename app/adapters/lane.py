"""Single-lane execution for non-thread-safe engines.

Nemotron keeps generate state on the model object, Libra CUDA graphs and
Pocket are not thread-safe either. The fix is identical everywhere: one
running turn plus a bounded queue, never threads. When the queue is full
the turn is rejected with ``engine_overloaded`` (HTTP 429 at the gateway)
instead of corrupting the engine or blocking unboundedly.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from app.adapters.base import BackendError


class SingleLaneExecutor:
    """One running turn plus ``queue_depth`` waiting turns."""

    def __init__(self, queue_depth: int = 4) -> None:
        self._run = asyncio.Lock()
        self._state = asyncio.Lock()
        self._held = 0
        self.queue_depth = queue_depth

    @property
    def depth(self) -> int:
        return self.queue_depth

    @asynccontextmanager
    async def slot(self) -> AsyncIterator[None]:
        async with self._state:
            if self._held >= 1 + self.queue_depth:
                raise BackendError(
                    f"engine overloaded (queue depth {self.queue_depth})",
                    code="engine_overloaded",
                    retryable=True,
                )
            self._held += 1
        try:
            async with self._run:
                yield
        finally:
            async with self._state:
                self._held -= 1
