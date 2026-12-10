"""Qwen3-TTS adapter tests + incremental-session contract validation."""

from __future__ import annotations

import httpx
import pytest

from app.adapters import get_tts_backend, list_tts_backends
from app.adapters.base import BackendError, CapabilityRecord
from app.adapters.fake import FakeTTSBackend
from app.adapters.qwen_tts import VERIFIED_VOICES, Qwen3TTSBackend

pytestmark = pytest.mark.anyio


def wav_response() -> httpx.Response:
    import struct

    pcm = struct.pack("<4h", 1, 2, 3, 4)
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF", 36 + len(pcm), b"WAVE", b"fmt ", 16, 1, 1,
        24000, 24000 * 2, 2, 16, b"data", len(pcm),
    )
    return httpx.Response(200, content=header + pcm, headers={"content-type": "audio/wav"})


async def test_verified_catalog_and_registry() -> None:
    backend = get_tts_backend("qwen3-tts", base_url="http://x", model="qwen")
    assert isinstance(backend, Qwen3TTSBackend)
    assert set(VERIFIED_VOICES) == {"ryan", "vivian", "aiden", "serena", "dylan", "eric", "sohee"}
    info = {row.name: row for row in list_tts_backends()}["qwen3-tts"]
    assert info.supports_streaming and not info.supports_voice_cloning


async def test_unknown_voice_rejected_before_dispatch() -> None:
    seen: list = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return wav_response()

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        backend = Qwen3TTSBackend("http://x", "qwen", client=client)
        with pytest.raises(BackendError) as exc:
            [c async for c in backend.synthesize("hi", voice="Chelsie")]
    assert exc.value.code == "invalid_voice"
    assert not seen, "engine must not be called for unknown voices"
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        backend = Qwen3TTSBackend("http://x", "qwen", client=client)
        chunks = [c async for c in backend.synthesize("hi", voice="RYAN")]
    assert chunks and chunks[0].sample_rate == 24000


def incremental_record() -> CapabilityRecord:
    return CapabilityRecord(
        id="fake/incremental-tts",
        tasks=("synthesize",),
        input_streaming="incremental",
        output_streaming="generation-streaming",
        partials="native",
        turn_ownership="external",
        voices=("fake-voice",),
        voice_ref_kinds=("name",),
        concurrency="shared-server",
        transports=("in-process",),
        license="apache-2.0",
    )


async def test_incremental_unsupported_without_declaration() -> None:
    backend = FakeTTSBackend(
        CapabilityRecord(id="x", tasks=("synthesize",), voices=("fake-voice",))
    )
    with pytest.raises(BackendError) as exc:
        backend.open_incremental(voice="fake-voice")
    assert exc.value.code == "unsupported_capability"


async def test_incremental_append_flush_reuse_cancel() -> None:
    backend = FakeTTSBackend(incremental_record())
    async with backend.open_incremental(voice="fake-voice") as session:
        await session.append_text("hello ")
        assert [c async for c in session.audio_deltas()] == []
        await session.append_text("world")
        await session.flush()
        first = [c async for c in session.audio_deltas()]
        assert first and first[-1].final
        assert [c.seq for c in first] == sorted(c.seq for c in first)
        await session.reuse()
        await session.append_text("again")
        await session.cancel()
        assert [c async for c in session.audio_deltas()] == []
