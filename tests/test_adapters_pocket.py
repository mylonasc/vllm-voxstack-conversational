"""Tests for the Pocket TTS adapter (in-process fakes only)."""

from __future__ import annotations

import base64
import json
import struct

import httpx
import pytest

from app.adapters import get_tts_backend, list_tts_backends
from app.adapters.base import BackendError
from app.adapters.pocket import POCKET_VOICES, PocketTTSAdapter

pytestmark = pytest.mark.anyio


def pcm16_tone(seconds: float = 0.25, *, rate: int = 24000) -> bytes:
    import math

    frames = [
        math.sin(2 * math.pi * 220.0 * i / rate) * 0.4
        for i in range(int(seconds * rate))
    ]
    return struct.pack(f"<{len(frames)}h", *(int(round(s * 32767)) for s in frames))


def sse_audio(pcm: bytes, *, rate: int = 24000) -> bytes:
    first = base64.b64encode(pcm[:480]).decode()
    second = base64.b64encode(pcm[480:]).decode()
    return (
        f"data: {json.dumps({'audio': first, 'sample_rate': rate})}\n\n"
        f"data: {json.dumps({'audio': second, 'sample_rate': rate})}\n\n"
        "data: [DONE]\n\n"
    ).encode()


async def test_registered_with_cloning() -> None:
    assert isinstance(
        get_tts_backend("pocket-tts", base_url="http://x"), PocketTTSAdapter
    )
    info = {row.name: row for row in list_tts_backends()}["pocket-tts"]
    assert info.supports_streaming and info.supports_voice_cloning
    assert set(info.voices) == set(POCKET_VOICES)


async def test_sse_frames_concatenate_and_done_terminates() -> None:
    pcm = pcm16_tone()
    body = sse_audio(pcm)

    def handler(request: httpx.Request) -> httpx.Response:
        sent = json.loads(request.content)
        assert sent["voice"] == "alba" and sent["stream"] is True
        return httpx.Response(
            200, content=body, headers={"content-type": "text/event-stream"}
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        backend = PocketTTSAdapter("http://pocket:8000", client=client)
        chunks = [c async for c in backend.synthesize("hi", voice="alba")]
    audio = b"".join(c.data for c in chunks if not c.final)
    assert audio == pcm
    assert chunks and chunks[-1].final


async def test_clone_voice_passthrough() -> None:
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(json.loads(request.content))
        return httpx.Response(200, content=sse_audio(pcm16_tone()))

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        backend = PocketTTSAdapter("http://pocket:8000", client=client)
        [
            c
            async for c in backend.synthesize(
                "hi", voice="hf://kyutai/tts-voices/tests/sample.wav"
            )
        ]
    assert seen["voice"] == "hf://kyutai/tts-voices/tests/sample.wav"


async def test_http_error_raises_backend_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="boom")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        backend = PocketTTSAdapter("http://pocket:8000", client=client)
        with pytest.raises(BackendError):
            [c async for c in backend.synthesize("hi", voice="alba")]
