"""Tests for the Pipecat voice-agent service.

Pipecat itself is an optional dependency of the test environment (it lives in
the agent image, not the gateway venv), so everything here skips cleanly when
it cannot be imported. The agent image build plus the checks below cover the
custom services.
"""

from __future__ import annotations

import io
import wave

import httpx
import pytest

pipecat = pytest.importorskip("pipecat")


def make_wav(samples: int = 1600, rate: int = 24000, channels: int = 1) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(channels)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(b"\x01\x02" * samples)
    return buffer.getvalue()


def gateway_response(status: int, **kwargs) -> httpx.Response:
    return httpx.Response(
        status, request=httpx.Request("POST", "http://gateway:8100/x"), **kwargs
    )


class FakeGateway:
    def __init__(self, response: httpx.Response) -> None:
        self.response = response
        self.calls: list[tuple[str, dict]] = []

    async def post(self, url: str, **kwargs) -> httpx.Response:
        self.calls.append((url, kwargs))
        return self.response

    async def aclose(self) -> None:
        pass


def make_settings(**overrides):
    from agent.config import AgentSettings

    values: dict = {"_env_file": None, "openai_api_key": "test-key"}
    values.update(overrides)
    return AgentSettings(**values)


async def collect(frames):
    return [frame async for frame in frames]


def test_decode_wav_pcm_mono() -> None:
    from agent.services import decode_wav_pcm

    pcm, rate = decode_wav_pcm(make_wav(100, 22050))
    assert rate == 22050
    assert pcm == b"\x01\x02" * 100


def test_decode_wav_pcm_stereo_to_mono() -> None:
    from agent.services import decode_wav_pcm

    pcm, rate = decode_wav_pcm(make_wav(100, 16000, channels=2))
    assert rate == 16000
    assert len(pcm) == 100


def test_decode_wav_pcm_rejects_non_wav() -> None:
    from agent.services import decode_wav_pcm

    with pytest.raises(ValueError):
        decode_wav_pcm(b"definitely not audio")


def test_stt_posts_segment_and_yields_transcript() -> None:
    from pipecat.frames.frames import TranscriptionFrame

    from agent.services import VoxStackSTTService

    async def run() -> None:
        service = VoxStackSTTService(make_settings())
        service._client = FakeGateway(gateway_response(200, json={"text": " hi "}))
        return await collect(service.run_stt(make_wav()))

    frames = __import__("asyncio").run(run())
    assert len(frames) == 1
    assert isinstance(frames[0], TranscriptionFrame)
    assert frames[0].text == "hi"


def test_stt_empty_text_yields_nothing() -> None:
    from agent.services import VoxStackSTTService

    async def run() -> None:
        service = VoxStackSTTService(make_settings())
        service._client = FakeGateway(gateway_response(200, json={"text": "   "}))
        return await collect(service.run_stt(make_wav()))

    import asyncio

    assert asyncio.run(run()) == [None]


def test_stt_upstream_error_yields_nothing() -> None:
    from agent.services import VoxStackSTTService

    async def run() -> None:
        service = VoxStackSTTService(make_settings())
        service._client = FakeGateway(gateway_response(503, json={"detail": "down"}))
        return await collect(service.run_stt(make_wav()))

    import asyncio

    assert asyncio.run(run()) == [None]


def test_tts_posts_text_and_yields_native_rate_audio() -> None:
    from pipecat.frames.frames import TTSAudioRawFrame

    from agent.services import VoxStackTTSService

    async def run() -> None:
        service = VoxStackTTSService(make_settings(tts_voice="Ryan"))
        service._client = FakeGateway(
            gateway_response(200, content=make_wav(800, 24000))
        )
        out = await collect(service.run_tts("hello", "ctx-9"))
        return out, service._client.calls

    import asyncio

    frames, calls = asyncio.run(run())
    assert len(frames) == 1
    assert isinstance(frames[0], TTSAudioRawFrame)
    assert frames[0].sample_rate == 24000
    assert frames[0].context_id == "ctx-9"
    assert len(frames[0].audio) == 1600
    url, kwargs = calls[0]
    assert url == "http://127.0.0.1:8100/v1/audio/speech"
    assert kwargs["json"] == {"input": "hello", "voice": "Ryan"}


def test_tts_upstream_error_yields_nothing() -> None:
    from agent.services import VoxStackTTSService

    async def run() -> None:
        service = VoxStackTTSService(make_settings())
        service._client = FakeGateway(gateway_response(404, content=b"nope"))
        return await collect(service.run_tts("hello", "ctx"))

    import asyncio

    assert asyncio.run(run()) == [None]


def test_raw_serializer_round_trip() -> None:
    from pipecat.frames.frames import (
        InputAudioRawFrame,
        OutputAudioRawFrame,
        TranscriptionFrame,
    )

    from agent.services import RawPcmSerializer

    async def run() -> None:
        serializer = RawPcmSerializer()
        incoming = await serializer.deserialize(b"\x00\x00" * 160)
        outgoing = await serializer.serialize(
            OutputAudioRawFrame(audio=b"\x01\x02" * 80, sample_rate=16000, num_channels=1)
        )
        ignored = await serializer.serialize(
            TranscriptionFrame(text="hi", user_id="", timestamp="t")
        )
        text_ignored = await serializer.deserialize("not bytes")
        return incoming, outgoing, ignored, text_ignored

    import asyncio

    incoming, outgoing, ignored, text_ignored = asyncio.run(run())
    assert isinstance(incoming, InputAudioRawFrame)
    assert incoming.sample_rate == 16000
    assert outgoing == b"\x01\x02" * 80
    assert ignored is None
    assert text_ignored is None


def test_agent_settings_urls() -> None:
    settings = make_settings(gateway_base_url="http://api:8100/")
    assert settings.stt_url == "http://api:8100/v1/audio/transcriptions"
    assert settings.tts_url == "http://api:8100/v1/audio/speech"


def test_stt_failure_log_names_status_and_body(caplog) -> None:
    import asyncio
    import logging

    from agent.services import VoxStackSTTService

    async def run() -> None:
        service = VoxStackSTTService(make_settings())
        service._client = FakeGateway(
            gateway_response(503, json={"detail": "engine overloaded"})
        )
        return await collect(service.run_stt(make_wav()))

    with caplog.at_level(logging.WARNING, logger="agent.services"):
        assert asyncio.run(run()) == [None]
    assert any(
        "503" in record.message and "engine overloaded" in record.message
        for record in caplog.records
    )


def test_tts_failure_log_names_status_and_body(caplog) -> None:
    import asyncio
    import logging

    from agent.services import VoxStackTTSService

    async def run() -> None:
        service = VoxStackTTSService(make_settings(tts_voice="Ryan"))
        service._client = FakeGateway(
            gateway_response(400, json={"message": "unknown voice 'Ryan'"})
        )
        return await collect(service.run_tts("hello", "ctx"))

    with caplog.at_level(logging.WARNING, logger="agent.services"):
        assert asyncio.run(run()) == [None]
    assert any(
        "400" in record.message
        and "unknown voice" in record.message
        and "Ryan" in record.message
        for record in caplog.records
    )
