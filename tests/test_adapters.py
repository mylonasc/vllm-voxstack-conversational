"""Fast adapter tests: in-process fakes only, no models or containers.

* HTTP backends run against ``httpx.MockTransport``.
* The realtime STT backend runs against ``conftest.FakeVLLM`` (the same
  fake the gateway tests use), with real ``websockets`` framing.
* Audio fixtures are synthesized in memory (``sine_wav``).
"""

from __future__ import annotations

import asyncio
import base64
import json
import math
import struct

import httpx
import pytest
from conftest import FakeVLLM

from app.adapters import (
    BackendError,
    get_stt_backend,
    get_tts_backend,
    list_stt_backends,
    list_tts_backends,
)
from app.adapters.audio import (
    parse_wav_header,
    resample_mono,
    sine_wav,
    wav_to_pcm16,
)
from app.adapters.openai_audio import OpenAISpeechTTS, OpenAITranscriptionsSTT
from app.adapters.stt import transcribe_pcm16_wav
from app.adapters.voxtral import VoxtralRealtimeSTT

pytestmark = pytest.mark.anyio

TEXTS_SHORT = "Hello, how can I help you today?"


def pcm16_tone(seconds: float = 0.5, *, rate: int = 16000) -> bytes:
    frames = [
        math.sin(2 * math.pi * 440.0 * i / rate) * 0.4
        for i in range(int(seconds * rate))
    ]
    return struct.pack(f"<{len(frames)}h", *(int(round(s * 32767)) for s in frames))


def wav_bytes(samples: bytes, *, rate: int = 24000) -> bytes:
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        36 + len(samples),
        b"WAVE",
        b"fmt ",
        16,
        1,
        1,
        rate,
        rate * 2,
        2,
        16,
        b"data",
        len(samples),
    )
    return header + samples


# --------------------------------------------------------------------------
# audio helpers
# --------------------------------------------------------------------------


def test_wav_round_trip_float_and_pcm() -> None:
    payload = sine_wav(0.25)
    pcm, rate, channels = wav_to_pcm16(payload)
    assert rate == 16000 and channels == 1
    assert len(pcm) == int(0.25 * 16000) * 2
    parsed = parse_wav_header(wav_bytes(pcm))
    assert parsed is not None and parsed[0] == 24000 and parsed[2] == 44


def test_wav_rejects_non_wav() -> None:
    with pytest.raises(ValueError):
        wav_to_pcm16(b"not audio at all..............")


def test_resample_changes_length() -> None:
    pcm8k = pcm16_tone(0.5, rate=8000)
    assert len(resample_mono(pcm8k, 8000, 16000)) == 2 * len(pcm8k)
    assert resample_mono(pcm8k, 8000, 8000) == pcm8k


# --------------------------------------------------------------------------
# registry
# --------------------------------------------------------------------------


def test_registry_lists_builtin_capabilities() -> None:
    stt = {info.name: info for info in list_stt_backends()}
    assert stt["voxtral-realtime"].supports_streaming
    assert not stt["voxtral-realtime"].supports_word_timestamps
    assert not stt["openai-transcriptions"].supports_streaming
    assert stt["openai-transcriptions"].supports_word_timestamps
    tts = {info.name: info for info in list_tts_backends()}
    assert tts["openai-speech"].supports_streaming
    assert not tts["openai-speech"].supports_voice_cloning


def test_registry_unknown_name_raises() -> None:
    with pytest.raises(BackendError):
        get_stt_backend("does-not-exist")
    with pytest.raises(BackendError):
        get_tts_backend("does-not-exist")


def test_registry_factories_construct() -> None:
    assert isinstance(
        get_stt_backend("voxtral-realtime", base_url="ws://x", model="m"),
        VoxtralRealtimeSTT,
    )
    assert isinstance(
        get_tts_backend("openai-speech", base_url="http://x", model="m"),
        OpenAISpeechTTS,
    )


# --------------------------------------------------------------------------
# OpenAI transcriptions STT
# --------------------------------------------------------------------------


def mock_transcriptions(payload: dict, *, status: int = 200) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/audio/transcriptions"
        assert request.method == "POST"
        return httpx.Response(status, json=payload)

    return httpx.MockTransport(handler)


async def test_transcriptions_json_text() -> None:
    transport = mock_transcriptions({"text": TEXTS_SHORT, "language": "en"})
    async with httpx.AsyncClient(transport=transport) as client:
        backend = OpenAITranscriptionsSTT("http://engine:8000", "cohere", client=client)
        result = await backend.transcribe(pcm16_tone(), language="en")
    assert result.text == TEXTS_SHORT
    assert result.language == "en"
    assert result.words == ()
    assert result.audio_seconds == pytest.approx(0.5)


async def test_transcriptions_verbose_words() -> None:
    payload = {
        "text": "hi there",
        "words": [
            {"word": "hi", "start": 0.1, "end": 0.2},
            {"word": "there", "start": 0.2, "end": 0.5},
        ],
    }
    transport = mock_transcriptions(payload)
    async with httpx.AsyncClient(transport=transport) as client:
        backend = OpenAITranscriptionsSTT("http://engine:8000", "cohere", client=client)
        result = await backend.transcribe(pcm16_tone())
    assert [w.text for w in result.words] == ["hi", "there"]
    assert result.words[0].start == pytest.approx(0.1)


async def test_transcriptions_http_error() -> None:
    transport = mock_transcriptions({"error": "boom"}, status=500)
    async with httpx.AsyncClient(transport=transport) as client:
        backend = OpenAITranscriptionsSTT("http://engine:8000", "cohere", client=client)
        with pytest.raises(BackendError):
            await backend.transcribe(pcm16_tone())


async def test_transcribe_wav_helper_resamples() -> None:
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["queries"] = len(request.content)
        return httpx.Response(200, json={"text": "ok"})

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        backend = OpenAITranscriptionsSTT("http://engine:8000", "cohere", client=client)
        result = await transcribe_pcm16_wav(backend, sine_wav(0.25, rate=8000))
    assert result.text == "ok"
    assert seen["queries"] > 0


# --------------------------------------------------------------------------
# OpenAI speech TTS
# --------------------------------------------------------------------------


async def test_speech_buffered_wav() -> None:
    pcm = pcm16_tone(0.25, rate=24000)
    body = wav_bytes(pcm, rate=24000)

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/audio/speech"
        return httpx.Response(200, content=body, headers={"content-type": "audio/wav"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        backend = OpenAISpeechTTS("http://tts:8000", "qwen", client=client)
        chunks = [
            chunk async for chunk in backend.synthesize(TEXTS_SHORT, voice="ryan")
        ]
    assert len(chunks) == 1
    assert chunks[0].final and chunks[0].sample_rate == 24000
    assert chunks[0].data == pcm


async def test_speech_sse_strips_header() -> None:
    pcm = pcm16_tone(0.25, rate=24000)
    header = wav_bytes(b"", rate=24000)  # header only, no samples
    first = base64.b64encode(header + pcm[:480]).decode()
    second = base64.b64encode(pcm[480:]).decode()
    sse = (
        f"event: delta\ndata: {json.dumps({'audio': first})}\n\n"
        f"event: delta\ndata: {json.dumps({'audio': second, 'sample_rate': 24000})}\n\n"
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, content=sse.encode(), headers={"content-type": "text/event-stream"}
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        backend = OpenAISpeechTTS("http://tts:8000", "qwen", client=client)
        chunks = [
            chunk async for chunk in backend.synthesize(TEXTS_SHORT, voice="ryan")
        ]
    assert b"".join(c.data for c in chunks) == pcm
    assert all(c.sample_rate == 24000 for c in chunks)


async def test_speech_http_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(502, text="bad gateway")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        backend = OpenAISpeechTTS("http://tts:8000", "qwen", client=client)
        with pytest.raises(BackendError):
            [chunk async for chunk in backend.synthesize(TEXTS_SHORT, voice="ryan")]


# --------------------------------------------------------------------------
# Voxtral realtime STT (in-process fake WebSocket server)
# --------------------------------------------------------------------------


async def test_voxtral_transcribe() -> None:
    server = FakeVLLM(text="hello world").start()
    try:
        backend = VoxtralRealtimeSTT(f"http://127.0.0.1:{server.port}", "test-model")
        result = await backend.transcribe(pcm16_tone(), language="en")
    finally:
        server.stop()
    assert result.text == "hello world"


async def test_voxtral_stream_partials_and_finalize() -> None:
    server = FakeVLLM(text="hello world").start()
    partials: list[str] = []
    try:
        backend = VoxtralRealtimeSTT(f"http://127.0.0.1:{server.port}", "test-model")
        async with backend.open_stream(on_partial=partials.append) as session:
            await session.append_audio(pcm16_tone(0.1))
            await session.append_audio(pcm16_tone(0.1))
            result = await session.finalize()
    finally:
        server.stop()
    assert result.text == "hello world"
    assert partials == ["hello", " world"]
    sent = [event.get("type") for event in server.received]
    assert "session.update" in sent
    assert "input_audio_buffer.append" in sent


async def test_voxtral_handshake_failure() -> None:
    async def _run() -> None:
        from websockets.asyncio.server import serve

        async def handle(websocket) -> None:
            await websocket.send(json.dumps({"type": "server-error"}))

        async with serve(handle, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            backend = VoxtralRealtimeSTT(f"http://127.0.0.1:{port}", "m", timeout=5.0)
            await backend.transcribe(pcm16_tone(0.05))

    with pytest.raises(BackendError):
        await asyncio.wait_for(_run(), timeout=15)
