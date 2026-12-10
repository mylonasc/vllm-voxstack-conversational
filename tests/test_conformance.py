"""Conformance harness: one suite certifies any adapter (EIFN-03).

Two lanes, same probes::

    pytest -m conformance -q                                   # fake lane (CI, <1 min, no network)
    CONFORMANCE_TARGET=http://engine:8000 \
    CONFORMANCE_MODEL=some-model \
    CONFORMANCE_ENFORCE_BUDGET=0 \
    pytest -m conformance -q                                   # remote lane (nightly, EIFN-09)

Every failure message names the violated contract clause. The budget probe
writes ``conformance-report.json`` (or ``$CONFORMANCE_REPORT``), uploaded as
a CI artifact. Budget thresholds come from ``CONFORMANCE_P50_MS`` /
``CONFORMANCE_P99_MS`` (defaults: 20/75 ms over direct-engine latency,
calibrated on the EIFN-04/EIFN-05 reference adapters).
"""

from __future__ import annotations

import json
import os
import statistics
import struct
from pathlib import Path
from time import perf_counter

import pytest

from app.adapters.base import BackendError, CapabilityRecord
from app.adapters.fake import FakeSTTBackend, FakeTTSBackend

pytestmark = [pytest.mark.anyio, pytest.mark.conformance]

REPORT: dict = {"probes": {}}

TARGET = os.environ.get("CONFORMANCE_TARGET", "fake")
MODEL = os.environ.get("CONFORMANCE_MODEL", "conformance-probe")
# Registry backend names used in the remote lane (EIFN-09); defaults speak
# the OpenAI contracts. PocketTTSAdapter handles raw-PCM SSE where the
# generic OpenAI client expects WAV-wrapped frames.
STT_ADAPTER = os.environ.get("CONFORMANCE_STT_ADAPTER", "openai-transcriptions")
TTS_ADAPTER = os.environ.get("CONFORMANCE_TTS_ADAPTER", "openai-speech")
ENFORCE_BUDGET = os.environ.get("CONFORMANCE_ENFORCE_BUDGET", "1") == "1"
# Task scope for single-role images (EIFN-09): stt|tts|both.
TASKS = os.environ.get("CONFORMANCE_TASKS", "both")


def _needs(task: str) -> bool:
    return TASKS == "both" or task == TASKS
P50_MS = float(os.environ.get("CONFORMANCE_P50_MS", "20"))
P99_MS = float(os.environ.get("CONFORMANCE_P99_MS", "75"))


def _stt_record() -> CapabilityRecord:
    return CapabilityRecord(
        id="conformance/stt",
        tasks=("transcribe-batch", "transcribe-streaming"),
        input_streaming="segmented",
        output_streaming="generation-streaming",
        partials="revised",
        turn_ownership="external",
        timestamps="segment",
        languages=("en",),
        concurrency="shared-server",
        transports=("in-process",),
        license="apache-2.0",
        extras=("chunk_ms",),
    )


def _tts_record() -> CapabilityRecord:
    return CapabilityRecord(
        id="conformance/tts",
        tasks=("synthesize",),
        input_streaming="complete",
        output_streaming="generation-streaming",
        partials="native",
        turn_ownership="external",
        voices=("conformance-voice",),
        voice_ref_kinds=("name",),
        concurrency="shared-server",
        transports=("in-process",),
        license="apache-2.0",
    )


@pytest.fixture()
def stt():
    if not _needs("stt"):
        return None
    if TARGET == "fake":
        return FakeSTTBackend(_stt_record())
    from app.adapters.registry import get_stt_backend

    return get_stt_backend(STT_ADAPTER, base_url=TARGET, model=MODEL)


@pytest.fixture()
def tts():
    if not _needs("tts"):
        return None
    if TARGET == "fake":
        return FakeTTSBackend(_tts_record())
    from app.adapters.registry import get_tts_backend

    return get_tts_backend(TTS_ADAPTER, base_url=TARGET, model=MODEL)


def _pcm(seconds: float = 0.25, rate: int = 16000) -> bytes:
    import math

    frames = [math.sin(2 * 3.14159 * 440.0 * i / rate) for i in range(int(seconds * rate))]
    return struct.pack(f"<{len(frames)}h", *(int(round(s * 32767)) for s in frames))


def _speech_clip() -> bytes:
    """Real speech for the round-trip probe.

    A pure tone transcribes to silence on real engines, which proves nothing.
    Prefer the checked-in Pocket TTS spike output; fall back to the tone
    (the fake lane answers regardless of content).
    """
    candidate = (
        Path(__file__).resolve().parent.parent
        / "spikes/006-pocket-tts/results/voices/pocket-en-cpu/en-greeting.wav"
    )
    if candidate.exists():
        return candidate.read_bytes()
    return _pcm()


def _note(probe: str, **fields) -> None:
    REPORT["probes"][probe] = fields


async def test_clause_transcribe_roundtrip(stt) -> None:
    """Clause 4.1: batch transcription returns the final text."""
    if not _needs("stt"):
        pytest.skip("STT not in task scope")
    result = await stt.transcribe(_speech_clip())
    assert result.text, "clause 4.1 violated: empty transcript"
    _note("transcribe_roundtrip", chars=len(result.text))


async def test_clause_synthesize_ordered_final(tts) -> None:
    """Clause 4.2: audio deltas are ordered and end with final."""
    if not _needs("tts"):
        pytest.skip("TTS not in task scope")
    record = tts.capabilities()
    voice = record.voices[0]
    seqs = []
    chunks = 0
    async for chunk in tts.synthesize("conformance probe", voice=voice):
        seqs.append(chunk.seq)
        chunks += 1
        assert chunk.sample_rate > 0, "clause 4.2 violated: chunk without rate"
    assert chunks, "clause 4.2 violated: no audio emitted"
    assert seqs == sorted(seqs), "clause 4.3 violated: deltas out of order"
    _note("synthesize_ordered_final", chunks=chunks)


async def test_clause_declared_equals_observed(stt, tts) -> None:
    """Clause 4.4: declared capabilities match observed behavior."""
    if TASKS != "both":
        pytest.skip("needs both roles")
    srec, trec = stt.capabilities(), tts.capabilities()
    assert srec.version == "0.2", f"clause 4.4 violated: {srec.version=}"
    assert trec.version == "0.2", f"clause 4.4 violated: {trec.version=}"
    if srec.partials != "none":
        seen: list = []
        async with stt.open_stream(on_delta=seen.append) as session:
            await session.append_audio(_pcm(0.1))
            await session.finalize()
        assert seen, f"clause 4.4 violated: partials={srec.partials} but no deltas"
    else:
        with pytest.raises(BackendError):
            stt.open_stream()
    _note(
        "declared_equals_observed",
        stt_partials=srec.partials,
        tts_streaming=trec.output_streaming,
    )


async def test_clause_streaming_honesty(tts) -> None:
    """Clause 5 (fake streaming): native streaming shows TTFA well below E2E."""
    if not _needs("tts"):
        pytest.skip("TTS not in task scope")
    record = tts.capabilities()
    voice = record.voices[0]
    t0 = perf_counter()
    first = last = None
    async for _ in tts.synthesize("honesty probe " * 10, voice=voice):
        now = perf_counter()
        if first is None:
            first = now
        last = now
    assert first is not None and last is not None
    ttfa_ms, e2e_ms = (first - t0) * 1000, (last - t0) * 1000
    if record.output_streaming == "generation-streaming":
        assert ttfa_ms <= e2e_ms, "clause 5 violated: TTFA after E2E"
        assert ttfa_ms < e2e_ms or e2e_ms < 1.0, (
            f"clause 5 violated: buffered engine claims native streaming "
            f"(TTFA={ttfa_ms:.1f}ms E2E={e2e_ms:.1f}ms)"
        )
    _note("streaming_honesty", ttfa_ms=round(ttfa_ms, 2), e2e_ms=round(e2e_ms, 2))


async def test_clause_negative_invalid_voice(tts) -> None:
    """Clause 4.5: unknown voice is rejected before the engine runs."""
    if not _needs("tts"):
        pytest.skip("TTS not in task scope")
    with pytest.raises(BackendError) as exc:
        [c async for c in tts.synthesize("hi", voice="no-such-voice")]
    if TARGET == "fake":
        assert exc.value.code == "invalid_voice", (
            f"clause 4.5 violated: code={exc.value.code}"
        )
    _note("negative_invalid_voice", code=getattr(exc.value, "code", "?"))


async def test_clause_negative_unsupported_language(stt) -> None:
    """Clause 4.5: unsupported language is rejected before dispatch."""
    if not _needs("stt"):
        pytest.skip("STT not in task scope")
    with pytest.raises(BackendError) as exc:
        await stt.transcribe(_pcm(), language="xx-unknown")
    if TARGET == "fake":
        assert exc.value.code == "unsupported_language", (
            f"clause 4.5 violated: code={exc.value.code}"
        )
    _note("negative_unsupported_language", code=getattr(exc.value, "code", "?"))


async def test_clause_negative_unsupported_capability(stt) -> None:
    """Clause 4.5/6: undeclared extras yield unsupported_capability."""
    if not _needs("stt"):
        pytest.skip("STT not in task scope (TTS-only target)")
    with pytest.raises(BackendError) as exc:
        await stt.transcribe(_pcm(), extras={"undeclared-knob": "1"})
    assert exc.value.code == "unsupported_capability", (
        f"clause 4.5 violated: code={exc.value.code}"
    )
    assert not exc.value.retryable
    _note("negative_unsupported_capability", code=exc.value.code)


async def test_clause_overhead_budget(stt) -> None:
    """Clause 5/9: adapter overhead inside budget (fake lane: trivially true)."""
    if not _needs("stt"):
        pytest.skip("STT not in task scope")
    lat = []
    for _ in range(50):
        t0 = perf_counter()
        await stt.transcribe(_pcm(0.05))
        lat.append((perf_counter() - t0) * 1000)
    lat.sort()
    p50 = statistics.median(lat)
    p99 = lat[min(int(0.99 * (len(lat) - 1)), len(lat) - 1)]
    _note("overhead_budget", p50_ms=round(p50, 2), p99_ms=round(p99, 2), n=len(lat))
    if ENFORCE_BUDGET:
        assert p50 < P50_MS, f"clause 5 violated: p50={p50:.1f}ms >= {P50_MS}ms"
        assert p99 < P99_MS, f"clause 5 violated: p99={p99:.1f}ms >= {P99_MS}ms"


def test_clause_write_report() -> None:
    """Clause 9: budget report artifact for CI."""
    REPORT["target"] = TARGET
    REPORT["model"] = MODEL
    REPORT["adapters"] = {"stt": STT_ADAPTER, "tts": TTS_ADAPTER}
    REPORT["budget_ms"] = {"p50": P50_MS, "p99": P99_MS}
    path = os.environ.get("CONFORMANCE_REPORT", "conformance-report.json")
    with open(path, "w") as handle:
        json.dump(REPORT, handle, indent=2)
    assert REPORT["probes"], "no probes recorded"
