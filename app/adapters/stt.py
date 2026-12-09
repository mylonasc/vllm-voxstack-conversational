"""Speech-to-text backend interface.

Every STT engine implements :class:`STTBackend.transcribe` (whole-file
batch).  Realtime engines additionally implement :meth:`STTBackend.open_stream`
which returns a session: audio is appended in PCM16 chunks, partial
transcripts stream through an ``on_partial`` callback, and
:meth:`STTStreamSession.finalize` resolves the final
:class:`~app.adapters.base.TranscriptionResult`.

Engines get a say through capability flags only — callers branch on
``supports_streaming`` / ``supports_word_timestamps``, never on model names.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

from app.adapters.base import BackendError, TranscriptionResult

# Gateway-internal PCM convention, mirroring ``SAMPLE_RATE`` in app/config.py.
SAMPLE_RATE = 16000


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


class STTBackend(Protocol):
    """Client for one STT engine's serving API."""

    name: str
    supports_streaming: bool
    supports_word_timestamps: bool

    async def transcribe(
        self,
        audio: bytes,
        *,
        sample_rate: int = SAMPLE_RATE,
        language: str | None = None,
    ) -> TranscriptionResult:
        """Transcribe one complete PCM16-mono clip.

        ``audio`` is raw PCM16 samples (no WAV header); ``sample_rate`` is
        its rate.  Backends that need another format transcode internally.
        """
        ...  # pragma: no cover - interface

    def open_stream(
        self,
        *,
        language: str | None = None,
        on_partial: Callable[[str], None] | None = None,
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
