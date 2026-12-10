"""Adapter protocol v2 tests: fake engines only, no models or containers.

Covers the EIFN-02 acceptance hooks: capability records, idempotent warm,
best-effort cancel, extras validation, typed errors, revisable STT deltas and
ordered TTS chunks.
"""

from __future__ import annotations

import pytest

from app.adapters.base import (
    BackendError,
    CapabilityRecord,
    TranscriptionDelta,
    validate_extras,
)
from app.adapters.fake import FakeSTTBackend, FakeTTSBackend

pytestmark = pytest.mark.anyio


def stt_record(**overrides) -> CapabilityRecord:
    base = dict(
        id="fake/stt",
        tasks=("transcribe-batch", "transcribe-streaming"),
        input_streaming="segmented",
        output_streaming="generation-streaming",
        partials="revised",
        turn_ownership="external",
        timestamps="segment",
        languages=("en", "de"),
        concurrency="shared-server",
        transports=("in-process",),
        license="apache-2.0",
        extras=("chunk_ms",),
    )
    base.update(overrides)
    return CapabilityRecord(**base)


def tts_record(**overrides) -> CapabilityRecord:
    base = dict(
        id="fake/tts",
        tasks=("synthesize",),
        input_streaming="complete",
        output_streaming="generation-streaming",
        partials="native",
        turn_ownership="external",
        voices=("fake-voice",),
        voice_ref_kinds=("name",),
        concurrency="shared-server",
        transports=("in-process",),
        license="apache-2.0",
    )
    base.update(overrides)
    return CapabilityRecord(**base)


async def test_capability_record_round_trip() -> None:
    record = stt_record()
    assert record.to_dict()["partials"] == "revised"
    assert record.to_dict()["version"] == "0.2"
    assert FakeSTTBackend(record).capabilities() is record


async def test_warm_is_idempotent() -> None:
    backend = FakeSTTBackend(stt_record())
    await backend.warm()
    await backend.warm()
    assert backend.warm_calls == 2  # no error, no state change required


async def test_cancel_never_raises() -> None:
    stt = FakeSTTBackend(stt_record())
    await stt.cancel()
    await stt.cancel("reset-session")
    assert stt.cancelled == ["clear-input", "reset-session"]
    async with stt.open_stream() as session:
        await session.cancel("cancel-generation")
        assert session.cancelled == ["cancel-generation"]
    tts = FakeTTSBackend(tts_record())
    await tts.cancel()
    assert tts.cancelled == ["cancel-generation"]


async def test_extras_validation_rejects_undeclared() -> None:
    backend = FakeSTTBackend(stt_record())
    with pytest.raises(BackendError) as exc:
        await backend.transcribe(b"\x00\x01" * 100, extras={"nope": "1"})
    assert exc.value.code == "unsupported_capability"
    assert not exc.value.retryable
    # Declared extras pass through.
    result = await backend.transcribe(b"\x00\x01" * 100, extras={"chunk_ms": "80"})
    assert result.text == "hello world"


def test_validate_extras_empty_is_noop() -> None:
    validate_extras((), None, what="x")
    validate_extras(("a",), {}, what="x")
    validate_extras(("a",), {"a": 1}, what="x")


async def test_typed_errors_before_dispatch() -> None:
    stt = FakeSTTBackend(stt_record())
    with pytest.raises(BackendError) as exc:
        await stt.transcribe(b"\x00\x01" * 100, language="el")
    assert exc.value.code == "unsupported_language"
    tts = FakeTTSBackend(tts_record())
    with pytest.raises(BackendError) as exc:
        [c async for c in tts.synthesize("hi", voice="chelsea")]
    assert exc.value.code == "invalid_voice"
    with pytest.raises(BackendError) as exc:
        [c async for c in tts.synthesize("hi", voice="clone:abc")]
    assert exc.value.code == "invalid_voice"  # cloning disabled on this record
    cloning = FakeTTSBackend(tts_record(voice_cloning=True))
    chunks = [c async for c in cloning.synthesize("hi", voice="clone:abc")]
    assert chunks[-1].final


async def test_stt_deltas_revise_by_id() -> None:
    seen: list[TranscriptionDelta] = []
    backend = FakeSTTBackend(stt_record(), transcript="hello world")
    async with backend.open_stream(on_delta=seen.append) as session:
        await session.append_audio(b"\x00\x01" * 100)
        result = await session.finalize()
    assert result.text == "hello world"
    assert seen, "partials=revised must emit deltas"
    assert all(d.segment_id == "s1" for d in seen)
    revisions = [d.revision for d in seen]
    assert revisions == sorted(revisions), "revisions must be monotonic"
    assert seen[-1].is_final
    # Replay by id: highest revision wins.
    applied: dict[str, TranscriptionDelta] = {}
    for delta in seen:
        prior = applied.get(delta.segment_id)
        if prior is None or delta.revision >= prior.revision:
            applied[delta.segment_id] = delta
    assert applied["s1"].text == "hello world"


async def test_tts_chunks_ordered_and_final() -> None:
    backend = FakeTTSBackend(tts_record())
    chunks = [c async for c in backend.synthesize("hi", voice="fake-voice")]
    assert [c.seq for c in chunks] == sorted(c.seq for c in chunks)
    assert chunks[-1].final
    assert all(c.sample_rate == 16000 for c in chunks)


async def test_backend_error_message_only_still_works() -> None:
    err = BackendError("boom")
    assert err.code == "internal" and not err.retryable
    assert err.upstream_status is None
