"""Text-to-speech backend interface.

Every TTS engine implements :meth:`TTSBackend.synthesize`, an async
generator of raw-PCM :class:`~app.adapters.base.SynthesisChunk`.  Batch-only
engines yield a single final chunk; streaming engines yield audio as it is
generated so callers can measure time-to-first-audio uniformly.  Header
stripping (WAV/SSE framing) is the adapter's job — chunks are always raw
PCM16 mono samples plus their rate.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Protocol

from app.adapters.base import SynthesisChunk


class TTSBackend(Protocol):
    """Client for one TTS engine's serving API."""

    name: str
    supports_streaming: bool
    supports_voice_cloning: bool
    voices: tuple[str, ...]

    def synthesize(
        self,
        text: str,
        *,
        voice: str,
        language: str | None = None,
    ) -> AsyncIterator[SynthesisChunk]:
        """Yield PCM16 audio chunks for ``text``; the last has ``final=True``."""
        ...  # pragma: no cover - interface
