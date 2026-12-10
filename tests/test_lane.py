"""Single-lane executor tests: no models, no network (stdlib only)."""

from __future__ import annotations

import asyncio
import base64
import json

import httpx
import pytest

from app.adapters.base import BackendError
from app.adapters.lane import SingleLaneExecutor
from app.adapters.pocket import PocketTTSAdapter

pytestmark = pytest.mark.anyio


async def test_overload_rejects_with_retryable_429_code() -> None:
    lane = SingleLaneExecutor(queue_depth=0)
    async with lane.slot():
        with pytest.raises(BackendError) as exc:
            async with lane.slot():
                pass
    assert exc.value.code == "engine_overloaded"
    assert exc.value.retryable


async def test_turns_serialize_never_overlap() -> None:
    lane = SingleLaneExecutor(queue_depth=8)
    active = 0
    peak = 0

    async def turn() -> None:
        nonlocal active, peak
        async with lane.slot():
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(0.01)
            active -= 1

    await asyncio.gather(*(turn() for _ in range(5)))
    assert peak == 1


async def test_slot_released_on_error() -> None:
    lane = SingleLaneExecutor(queue_depth=0)
    with pytest.raises(RuntimeError):
        async with lane.slot():
            raise RuntimeError("boom")
    async with lane.slot():
        pass


def _sse(pcm: bytes, rate: int = 24000) -> bytes:
    return (
        f"data: {json.dumps({'audio': base64.b64encode(pcm).decode(), 'sample_rate': rate})}\n\n"
        "data: [DONE]\n\n"
    ).encode()


async def test_pocket_adapter_queue_full_fails_fast() -> None:
    body = _sse(b"\x00\x01" * 480)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, content=body, headers={"content-type": "text/event-stream"}
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        backend = PocketTTSAdapter(
            "http://pocket:8000", max_queue=0, client=client
        )
        assert backend.capabilities().queue_depth == 0  # deployment-specific
        async with backend._lane.slot():  # occupy the single lane
            gen = backend.synthesize("hi", voice="alba")
            with pytest.raises(BackendError) as exc:
                async for _ in gen:
                    pass
        assert exc.value.code == "engine_overloaded"
        assert exc.value.retryable
