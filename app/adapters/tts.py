"""Text-to-speech backend interface (realtime-first).

Every TTS engine implements :meth:`TTSBackend.synthesize`, an async
generator of raw-PCM :class:`~app.adapters.base.SynthesisChunk`. Batch-only
engines yield a single final chunk; streaming engines yield ordered audio
deltas (``seq`` + ``final``) as they are generated so callers can measure
time-to-first-audio uniformly. Header stripping (WAV/SSE framing) is the
adapter's job — chunks are always raw PCM16 mono samples plus their rate.

Incremental text input (append/flush/reuse across utterances) is the
separate :class:`TTSIncrementalSession` profile: a bidirectional session
for engines with native incremental inference. Gateway sentence-splitting
is not native streaming and must be declared as delivery chunking.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Mapping
from typing import Any, Protocol

from app.adapters.base import BackendError, CancelKind, CapabilityRecord, SynthesisChunk


class TTSIncrementalSession(Protocol):
    """One incremental synthesis turn: text in, audio deltas out."""

    async def __aenter__(self) -> TTSIncrementalSession: ...  # pragma: no cover - interface

    async def __aexit__(self, *exc: object) -> None: ...  # pragma: no cover - interface

    async def append_text(self, text: str) -> None:
        """Append input text; may emit audio deltas before flush."""
        ...  # pragma: no cover - interface

    async def flush(self) -> None:
        """End-of-input: generate trailing audio for buffered text."""
        ...  # pragma: no cover - interface

    async def reuse(self) -> None:
        """Start a new utterance on the kept-alive synthesis context."""
        ...  # pragma: no cover - interface

    def audio_deltas(self) -> AsyncIterator[SynthesisChunk]:
        """Yield ordered audio deltas for this turn."""
        ...  # pragma: no cover - interface

    async def cancel(self, kind: CancelKind = "cancel-generation") -> None:
        """Best-effort cancel; default no-op."""
        ...  # pragma: no cover - interface


class TTSBackend(Protocol):
    """Client for one TTS engine's serving API."""

    name: str
    supports_streaming: bool
    supports_voice_cloning: bool
    voices: tuple[str, ...]

    def capabilities(self) -> CapabilityRecord:
        """Versioned capability profile (epic §4.4); defaults derived."""
        ...  # pragma: no cover - interface

    async def warm(self) -> None:
        """Idempotent warmup; gates /ready. Default no-op."""
        ...  # pragma: no cover - interface

    def synthesize(
        self,
        text: str,
        *,
        voice: str,
        language: str | None = None,
        extras: Mapping[str, Any] | None = None,
    ) -> AsyncIterator[SynthesisChunk]:
        """Yield PCM16 audio chunks for ``text``; the last has ``final=True``."""
        ...  # pragma: no cover - interface

    def open_incremental(
        self,
        *,
        voice: str,
        language: str | None = None,
        extras: Mapping[str, Any] | None = None,
    ) -> TTSIncrementalSession:
        """Open an incremental text-in/audio-out session.

        Raises :class:`BackendError` unless the capability
        ``input_streaming == incremental`` is declared.
        """
        raise BackendError(f"{self.name} does not support incremental synthesis")
