"""Tests for the Libra-TTS adapter (in-process fakes only)."""

from __future__ import annotations

import base64
import json
import struct

import httpx
import pytest

from app.adapters import get_tts_backend, list_tts_backends
from app.adapters.base import BackendError
from app.adapters.libra import LIBRA_VOICES, LibraTTSAdapter

pytestmark = pytest.mark.anyio


def pcm16_tone(seconds: float = 0.25, *, rate: int = 24000) -> bytes:
    import math

    frames = [
        math.sin(2 * math.pi * 220.0 * i / rate) * 0.4
        for i in range(int(seconds * rate))
    ]
    return struct.pack(f"<{len(frames)}h", *(int(round(s * 32767)) for s in frames))


def sse_audio(text: str, pcm: bytes, *, rate: int = 24000) -> bytes:
    first = base64.b64encode(pcm[:480]).decode()
    second = base64.b64encode(pcm[480:]).decode()
    return (
        f"data: {json.dumps({'audio': first, 'sample_rate': rate})}\n\n"
        f"data: {json.dumps({'audio': second, 'sample_rate': rate})}\n\n"
        "data: [DONE]\n\n"
    ).encode()


async def test_registered_with_voices() -> None:
    assert isinstance(
        get_tts_backend("libra-tts", base_url="http://x"), LibraTTSAdapter
    )
    info = {row.name: row for row in list_tts_backends()}["libra-tts"]
    assert info.supports_streaming and not info.supports_voice_cloning
    assert set(info.voices) == set(LIBRA_VOICES)


async def test_sse_frames_concatenate_and_done_terminates() -> None:
    pcm = pcm16_tone()
    body = sse_audio("hi", pcm)

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/audio/speech"
        sent = json.loads(request.content)
        assert sent["voice"] == "nina" and sent["stream"] is True
        return httpx.Response(
            200, content=body, headers={"content-type": "text/event-stream"}
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        backend = LibraTTSAdapter("http://libra:8000", client=client)
        chunks = [c async for c in backend.synthesize("hi", voice="nina")]
    audio = b"".join(c.data for c in chunks if not c.final)
    assert audio == pcm
    assert all(c.sample_rate == 24000 for c in chunks if not c.final)
    assert chunks and chunks[-1].final


async def test_http_error_raises_backend_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="boom")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        backend = LibraTTSAdapter("http://libra:8000", client=client)
        with pytest.raises(BackendError):
            [c async for c in backend.synthesize("hi", voice="nina")]


async def test_style_extras_reaches_server_and_undeclared_rejected() -> None:
    import base64 as _b64

    pcm = pcm16_tone(0.1)
    frame = _b64.b64encode(pcm).decode()
    body = f"data: {json.dumps({'audio': frame, 'sample_rate': 24000})}\n\ndata: [DONE]\n\n".encode()
    seen: list = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(
            200, content=body, headers={"content-type": "text/event-stream"}
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        backend = LibraTTSAdapter("http://libra:8000", client=client)
        [c async for c in backend.synthesize("hi", voice="nina", extras={"style": "narration"})]
    assert seen and seen[0].get("style") == "narration"

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        backend = LibraTTSAdapter("http://libra:8000", client=client)
        with pytest.raises(BackendError) as exc:
            [c async for c in backend.synthesize("hi", voice="nina", extras={"pitch": "high"})]
    assert exc.value.code == "unsupported_capability"
