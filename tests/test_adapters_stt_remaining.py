"""Remaining STT adapter tests: shared error mapping, honesty, baseline."""

from __future__ import annotations

import httpx
import pytest

from app.adapters.base import BackendError, raise_http_error
from app.adapters.registry import get_stt_backend
from app.adapters.whisper import FasterWhisperSTT

pytestmark = pytest.mark.anyio


@pytest.mark.parametrize(
    "status,code,retryable",
    [
        (400, "bad_audio", False),
        (413, "audio_too_long", False),
        (429, "engine_overloaded", True),
        (503, "engine_loading", True),
        (504, "upstream_timeout", True),
        (500, "internal", False),
    ],
)
def test_raise_http_error_mapping(status: int, code: str, retryable: bool) -> None:
    with pytest.raises(BackendError) as exc:
        raise_http_error("probe", status=status, body="boom")
    assert exc.value.code == code
    assert exc.value.retryable == retryable
    if status in (429, 503, 504, 500):
        assert exc.value.upstream_status == status


async def test_openai_base_maps_typed_errors() -> None:
    from app.adapters.openai_audio import OpenAITranscriptionsSTT

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="loading")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        backend = OpenAITranscriptionsSTT("http://x", "m", client=client)
        with pytest.raises(BackendError) as exc:
            await backend.transcribe(b"\x00\x01" * 100)
    assert exc.value.code == "engine_loading"
    assert exc.value.retryable


async def test_whisper_baseline_registry_and_words() -> None:
    backend = get_stt_backend("faster-whisper", base_url="http://x", model="base")
    assert isinstance(backend, FasterWhisperSTT)
    assert backend.capabilities().timestamps == "word"

    payload = {
        "text": "hi there",
        "language": "en",
        "words": [{"word": "hi", "start": 0.0, "end": 0.2}],
    }

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=payload)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        backend = FasterWhisperSTT("http://x", "base", client=client)
        result = await backend.transcribe(b"\x00\x01" * 8000)
    assert result.text == "hi there"
    assert result.words[0].text == "hi"


async def test_voxtral_returns_no_language_claim() -> None:
    """The engine ignores language; the adapter must not pretend otherwise."""
    import asyncio
    import json

    from websockets.asyncio.server import serve

    from app.adapters.voxtral import VoxtralRealtimeSTT

    async def handle(websocket) -> None:
        await websocket.send(json.dumps({"type": "session.created", "id": "s"}))
        async for raw in websocket:
            event = json.loads(raw)
            if event.get("type") == "input_audio_buffer.commit" and event.get("final"):
                await websocket.send(json.dumps({"type": "transcription.done", "text": "hi"}))
                return

    async with serve(handle, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        backend = VoxtralRealtimeSTT(f"http://127.0.0.1:{port}", "m", timeout=5.0)
        result = await asyncio.wait_for(
            backend.transcribe(b"\x00\x01" * 100, language="en"), timeout=15
        )
    assert result.text == "hi"
    assert result.language is None


async def test_typed_envelope_survives_generic_mapping() -> None:
    """A server-sent closed-set code beats the status heuristic (EIFN-10)."""
    from app.adapters.openai_audio import OpenAITranscriptionsSTT

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            400,
            json={"message": "unsupported language: xx",
                  "code": "unsupported_language", "retryable": False},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        backend = OpenAITranscriptionsSTT("http://x", "m", client=client)
        with pytest.raises(BackendError) as exc:
            await backend.transcribe(b"\x00\x01" * 100, language="xx")
    assert exc.value.code == "unsupported_language"
    assert exc.value.upstream_status == 400
