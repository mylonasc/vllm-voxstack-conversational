"""Tests for the Nemotron adapter (in-process fakes only)."""

from __future__ import annotations

import pytest

from app.adapters import get_stt_backend, list_stt_backends
from app.adapters.base import BackendError
from app.adapters.nemotron import NemotronStreamingSTT

pytestmark = pytest.mark.anyio


async def test_registered_batch_only_with_chunk() -> None:
    backend = get_stt_backend(
        "nemotron-streaming",
        base_url="http://x",
        model="nvidia/nemotron-speech-streaming-en-0.6b",
        chunk_ms=560,
    )
    assert isinstance(backend, NemotronStreamingSTT)
    assert backend._chunk_ms == 560
    info = {row.name: row for row in list_stt_backends()}["nemotron-streaming"]
    assert not info.supports_streaming


async def test_chunk_ms_forwarded_to_server() -> None:
    import httpx

    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = request.content
        return httpx.Response(200, json={"text": "hi"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        backend = NemotronStreamingSTT("http://x", "m", chunk_ms=160, client=client)
        result = await backend.transcribe(b"\x00\x00" * 8000)
    assert result.text == "hi"
    assert b"160" in seen["body"]


async def test_open_stream_unsupported() -> None:
    backend = NemotronStreamingSTT("http://x", "m")
    with pytest.raises(BackendError):
        backend.open_stream()
