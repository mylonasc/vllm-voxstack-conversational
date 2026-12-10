"""Speech-to-text backend interface (realtime-first).

Every STT engine implements :class:`STTBackend.transcribe` (whole-file
batch, dispatched natively — never by replaying through a realtime socket).
Realtime engines additionally implement :meth:`STTBackend.open_stream`
which returns a session: audio is appended in PCM16 chunks, partial
hypotheses stream as :class:`TranscriptionDelta` (revisable by segment id,
never assumed append-only), and :meth:`STTStreamSession.finalize` resolves
the final :class:`~app.adapters.base.TranscriptionResult`.

Engines get a say through capability records only — callers branch on
``capabilities()``, never on model names. ``on_partial(str)`` is kept for
backward compatibility; new code uses ``on_delta``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, Protocol

from app.adapters.base import (
    BackendError,
    CancelKind,
    CapabilityRecord,
    TranscriptionDelta,
    TranscriptionResult,
)

# Gateway-internal PCM convention, mirroring ``SAMPLE_RATE`` in app/config.py.
SAMPLE_RATE = 16000

# Legacy text-only partial callback (kept; new code prefers on_delta).
PartialCallback = Callable[[str], None]
DeltaCallback = Callable[[TranscriptionDelta], None]


class STTStreamSession(Protocol):
    """One live transcription turn on a streaming-capable backend."""

    async def __aenter__(self) -> STTStreamSession: ...  # pragma: no cover - interface

    async def __aexit__(self, *exc: object) -> None: ...  # pragma: no cover - interface

    async def append_audio(self, pcm16: bytes) -> None:
        """Append raw PCM16 mono audio (any chunking; resampled by caller)."""
        ...  # pragma: no cover - interface

    async def finalize(self) -> TranscriptionResult:
        """Close the turn's input and wait for the final transcript."""
        ...  # pragma: no cover - interface

    async def cancel(self, kind: CancelKind = "clear-input") -> None:
        """Best-effort cancel; default no-op for backends without support."""
        ...  # pragma: no cover - interface


class STTBackend(Protocol):
    """Client for one STT engine's serving API."""

    name: str
    supports_streaming: bool
    supports_word_timestamps: bool

    def capabilities(self) -> CapabilityRecord:
        """Versioned capability profile (epic §4.4); defaults derived."""
        ...  # pragma: no cover - interface

    async def warm(self) -> None:
        """Idempotent warmup; gates /ready. Default no-op."""
        ...  # pragma: no cover - interface

    async def transcribe(
        self,
        audio: bytes,
        *,
        sample_rate: int = SAMPLE_RATE,
        language: str | None = None,
        extras: Mapping[str, Any] | None = None,
    ) -> TranscriptionResult:
        """Transcribe one complete PCM16-mono clip.

        ``audio`` is raw PCM16 samples (no WAV header); ``sample_rate`` is
        its rate.  Backends that need another format transcode internally.
        Dispatched natively to the batch endpoint; never via realtime replay.
        """
        ...  # pragma: no cover - interface

    def open_stream(
        self,
        *,
        language: str | None = None,
        on_partial: PartialCallback | None = None,
        on_delta: DeltaCallback | None = None,
        extras: Mapping[str, Any] | None = None,
    ) -> STTStreamSession:
        """Open a realtime session.  Raises :class:`BackendError` unless
        ``supports_streaming``."""
        raise BackendError(f"{self.name} does not support streaming")


async def transcribe_pcm16_wav(
    backend: STTBackend, payload: bytes, *, language: str | None = None
) -> TranscriptionResult:
    """Transcribe a WAV payload through any backend.

    Decodes the (possibly float-encoded) WAV to PCM16 mono at 16 kHz and
    forwards the raw samples, so spike harnesses and future gateway code
    share one entry point regardless of container format.
    """
    from app.adapters.audio import wav_to_pcm16

    pcm16, rate, _ = wav_to_pcm16(payload)
    if rate != SAMPLE_RATE:
        from app.adapters.audio import resample_mono

        pcm16 = resample_mono(pcm16, rate, SAMPLE_RATE)
    return await backend.transcribe(pcm16, sample_rate=SAMPLE_RATE, language=language)
