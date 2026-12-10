"""Production harness tests: in-process apps only, no models or GPUs."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "engines"))

import pytest
from fastapi.testclient import TestClient
from harness import EngineHarness, HarnessError

pytestmark = pytest.mark.anyio

STT_RECORD = {
    "id": "test/stt",
    "version": "0.2",
    "tasks": ["transcribe-batch"],
    "input_streaming": "complete",
    "output_streaming": "buffered",
    "partials": "none",
    "turn_ownership": "external",
    "timestamps": "none",
    "languages": ["en"],
    "concurrency": "shared-server",
    "transports": ["http"],
    "license": "mit",
    "extras": ["chunk_ms"],
}

TTS_RECORD = {
    "id": "test/tts",
    "version": "0.2",
    "tasks": ["synthesize"],
    "input_streaming": "complete",
    "output_streaming": "generation-streaming",
    "partials": "native",
    "turn_ownership": "external",
    "voices": ["test-voice"],
    "voice_cloning": False,
    "voice_ref_kinds": ["name"],
    "concurrency": "single-lane",
    "queue_depth": 0,
    "transports": ["http"],
    "license": "mit",
    "extras": [],
}


def stt_app(**overrides):  # type: ignore[no-untyped-def]
    calls: list = []

    def handle(audio: bytes, *, language, prompt, response_format, extras):
        calls.append((audio, language, extras))
        return {"text": "hi", "language": language or "en"}

    kw = {"record": dict(STT_RECORD), "stt_handler": handle}
    kw.update(overrides)
    harness = EngineHarness(**kw)
    return harness.create_app(), calls


def tts_app(**overrides):  # type: ignore[no-untyped-def]
    calls: list = []

    def handle(text, *, voice, language, style, extras):
        calls.append((text, voice))
        yield b"\x00\x01" * 100, 24000
        yield b"\x02\x03" * 100, 24000

    kw = {"record": dict(TTS_RECORD), "tts_handler": handle}
    kw.update(overrides)
    harness = EngineHarness(**kw)
    return harness.create_app(), calls


def test_models_and_ready_gating() -> None:
    app, _ = stt_app()
    with TestClient(app) as client:
        body = client.get("/v1/models").json()
        assert body["data"][0]["capabilities"]["id"] == "test/stt"
        assert client.get("/health").json() == {"status": "ok"}
        assert client.get("/ready").json()["status"] == "ready"

    def fail():
        raise RuntimeError("weights missing")

    app, _ = stt_app(warm_fn=fail)
    with TestClient(app) as client:
        assert client.get("/ready").status_code == 503


def test_auth_optional_but_enforced() -> None:
    app, _ = stt_app(api_key="secret")
    with TestClient(app) as client:
        assert client.get("/v1/models").status_code == 401
        ok = client.get("/v1/models", headers={"Authorization": "Bearer secret"})
        assert ok.status_code == 200


def test_transcribe_round_trip_and_language_gate() -> None:
    app, calls = stt_app()
    with TestClient(app) as client:
        good = client.post(
            "/v1/audio/transcriptions",
            files={"file": ("c.pcm", b"\x00\x01" * 100, "audio/x-pcm")},
            data={"language": "en"},
        )
        assert good.status_code == 200, good.text
        assert good.json()["text"] == "hi"
        assert calls and calls[0][1] == "en"

        bad = client.post(
            "/v1/audio/transcriptions",
            files={"file": ("c.pcm", b"\x00\x01" * 100, "audio/x-pcm")},
            data={"language": "xx"},
        )
        assert bad.status_code == 400
        assert bad.json()["code"] == "unsupported_language"
        assert len(calls) == 1, "engine must not run on rejected input"


def test_size_limit_and_undeclared_extras() -> None:
    app, calls = stt_app(max_upload_bytes=10)
    with TestClient(app) as client:
        big = client.post(
            "/v1/audio/transcriptions",
            files={"file": ("c.pcm", b"\x00" * 100, "audio/x-pcm")},
        )
        assert big.status_code == 413
        assert big.json()["code"] == "audio_too_long"

    app, _ = stt_app()
    with TestClient(app) as client:
        unknown = client.post(
            "/v1/audio/transcriptions",
            files={"file": ("c.pcm", b"\x00" * 10, "audio/x-pcm")},
            data={"nope": "1"},
        )
        assert unknown.status_code == 422
        assert unknown.json()["code"] == "unsupported_capability"


def test_typed_error_mapping() -> None:
    def handle(audio, *, language, prompt, response_format, extras):
        raise HarnessError("still warming", code="engine_loading", status=503,
                           retryable=True)

    harness = EngineHarness(record=dict(STT_RECORD), stt_handler=handle)
    with TestClient(harness.create_app()) as client:
        response = client.post(
            "/v1/audio/transcriptions",
            files={"file": ("c.pcm", b"\x00" * 10, "audio/x-pcm")},
        )
        assert response.status_code == 503
        body = response.json()
        assert body["code"] == "engine_loading" and body["retryable"] is True


def test_speech_buffered_and_streamed() -> None:
    app, calls = tts_app()
    with TestClient(app) as client:
        bad = client.post("/v1/audio/speech",
                          json={"input": "hi", "voice": "nope"})
        assert bad.status_code == 400
        assert bad.json()["code"] == "invalid_voice"
        assert not calls, "engine must not run on unknown voice"

        wav = client.post("/v1/audio/speech",
                          json={"input": "hi", "voice": "test-voice"})
        assert wav.status_code == 200
        assert wav.content[:4] == b"RIFF"

        sse = client.post("/v1/audio/speech",
                          json={"input": "hi", "voice": "test-voice", "stream": True})
        assert sse.status_code == 200
        text = sse.text
        assert text.count("data: ") == 3  # 2 chunks + DONE
        assert text.strip().endswith("data: [DONE]")
        assert len(calls) == 2


async def test_queue_full_rejects_429() -> None:
    import asyncio

    import httpx

    release = asyncio.Event()
    started = asyncio.Event()

    async def blocking(text, *, voice, language, style, extras):
        started.set()
        await release.wait()
        yield b"\x00" * 10, 24000

    harness = EngineHarness(record=dict(TTS_RECORD), tts_handler=blocking)
    app = harness.create_app()
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport,
                                 base_url="http://t") as client:
        first = asyncio.ensure_future(
            client.post("/v1/audio/speech",
                        json={"input": "one", "voice": "test-voice", "stream": True}))
        await asyncio.wait_for(started.wait(), timeout=10)
        second = await client.post(
            "/v1/audio/speech",
            json={"input": "two", "voice": "test-voice", "stream": True})
        assert second.status_code == 429
        assert second.json()["code"] == "engine_overloaded"
        release.set()
        response = await first
        assert response.status_code == 200
