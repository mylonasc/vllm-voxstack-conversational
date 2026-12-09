"""Shared value types and errors for speech-backend adapters."""

from __future__ import annotations

from dataclasses import dataclass, field


class BackendError(RuntimeError):
    """Raised when a speech backend cannot serve a request.

    Transport failures, non-2xx responses, protocol violations and
    unsupported operations all surface as this (or a subclass), so callers
    only catch one type.
    """


@dataclass(frozen=True)
class Word:
    """One transcribed word with second-granularity timestamps."""

    text: str
    start: float
    end: float


@dataclass(frozen=True)
class TranscriptionResult:
    """Batch (or finalized streaming) transcription."""

    text: str
    language: str | None = None
    words: tuple[Word, ...] = ()
    audio_seconds: float | None = None


@dataclass(frozen=True)
class SynthesisChunk:
    """One piece of synthesized audio: always raw PCM16 mono samples."""

    data: bytes
    sample_rate: int
    channels: int = 1
    sample_width: int = 2
    final: bool = False


@dataclass(frozen=True)
class BackendInfo:
    """Registry row describing one backend's capabilities."""

    name: str
    task: str
    supports_streaming: bool
    supports_word_timestamps: bool = False
    supports_voice_cloning: bool = False
    voices: tuple[str, ...] = field(default_factory=tuple)
