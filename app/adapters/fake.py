"""In-process fake engines for the fast test lane (no models, no network).

Driven by a :class:`CapabilityRecord`, so the same suite can assert
declared == observed: the fake honors ``partials``, ``voices``,
``voice_cloning``, ``languages`` and ``extras`` exactly as a conformant
server would.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable

from app.adapters.base import (
    BackendError,
    CancelKind,
    CapabilityRecord,
    Segment,
    SynthesisChunk,
    TranscriptionDelta,
    TranscriptionResult,
    validate_extras,
)
from app.adapters.stt import SAMPLE_RATE


class _FakeSTTSession:
    """One fake turn: revisable deltas, then a final result."""

    def __init__(
        self,
        record: CapabilityRecord,
        transcript: str,
        language: str | None,
        on_partial: Callable[[str], None] | None,
        on_delta: Callable[[TranscriptionDelta], None] | None,
    ) -> None:
        self._record = record
        self._transcript = transcript
        self._language = language
        self._on_partial = on_partial
        self._on_delta = on_delta
        self.cancelled: list[CancelKind] = []
        self._audio = bytearray()

    async def __aenter__(self) -> _FakeSTTSession:
        return self

    async def __aexit__(self, *exc: object) -> None:
        return None

    async def append_audio(self, pcm16: bytes) -> None:
        self._audio += pcm16

    async def finalize(self) -> TranscriptionResult:
        words = self._transcript.split()
        if self._record.partials != "none" and words:
            # Emit progressive hypotheses, then one revision replacing them.
            for i in range(1, len(words)):
                self._emit(" ".join(words[:i]), revision=i)
            self._emit(self._transcript, revision=len(words), is_final=True)
        segments = (
            Segment(id="s1", text=self._transcript, is_final=True),
        )
        return TranscriptionResult(
            text=self._transcript, language=self._language, segments=segments
        )

    def _emit(self, text: str, *, revision: int, is_final: bool = False) -> None:
        if self._on_partial:
            self._on_partial(text)
        if self._on_delta:
            self._on_delta(
                TranscriptionDelta(
                    text=text,
                    segment_id="s1",
                    revision=revision,
                    is_final=is_final,
                    language=self._language,
                )
            )

    async def cancel(self, kind: CancelKind = "clear-input") -> None:
        self.cancelled.append(kind)


class FakeSTTBackend:
    """Fake STT honoring its capability record."""

    name = "fake-stt"
    supports_streaming = True
    supports_word_timestamps = False

    def __init__(
        self,
        record: CapabilityRecord,
        transcript: str = "hello world",
        *,
        fail_with: BackendError | None = None,
    ) -> None:
        self._record = record
        self._transcript = transcript
        self._fail_with = fail_with
        self.warm_calls = 0
        self.cancelled: list[CancelKind] = []

    def capabilities(self) -> CapabilityRecord:
        return self._record

    async def warm(self) -> None:
        self.warm_calls += 1

    async def transcribe(
        self,
        audio: bytes,
        *,
        sample_rate: int = SAMPLE_RATE,
        language: str | None = None,
        extras: dict | None = None,
    ) -> TranscriptionResult:
        validate_extras(self._record.extras, extras, what="fake transcription")
        if self._fail_with is not None:
            raise self._fail_with
        if language and language not in self._record.languages:
            raise BackendError(
                f"unsupported language: {language}",
                code="unsupported_language",
            )
        async with self.open_stream(language=language) as session:
            await session.append_audio(audio)
            return await session.finalize()

    def open_stream(
        self,
        *,
        language: str | None = None,
        on_partial: Callable[[str], None] | None = None,
        on_delta: Callable[[TranscriptionDelta], None] | None = None,
        extras: dict | None = None,
    ):
        validate_extras(self._record.extras, extras, what="fake stream")
        if self._record.partials == "none" and (
            self._record.input_streaming == "complete"
        ):
            raise BackendError(
                "fake backend declares no streaming",
                code="unsupported_capability",
            )
        return _FakeSTTSession(
            self._record, self._transcript, language, on_partial, on_delta
        )

    async def cancel(self, kind: CancelKind = "clear-input") -> None:
        self.cancelled.append(kind)


class FakeTTSBackend:
    """Fake TTS honoring its capability record."""

    name = "fake-tts"
    supports_streaming = True
    supports_voice_cloning = False
    voices = ("fake-voice",)

    def __init__(
        self,
        record: CapabilityRecord,
        pcm: bytes = b"\x00\x01" * 1600,
        sample_rate: int = 16000,
    ) -> None:
        self._record = record
        self._pcm = pcm
        self._sample_rate = sample_rate
        self.warm_calls = 0
        self.cancelled: list[CancelKind] = []

    def capabilities(self) -> CapabilityRecord:
        return self._record

    async def warm(self) -> None:
        self.warm_calls += 1

    async def synthesize(
        self,
        text: str,
        *,
        voice: str,
        language: str | None = None,
        extras: dict | None = None,
    ) -> AsyncIterator[SynthesisChunk]:
        validate_extras(self._record.extras, extras, what="fake synthesis")
        if voice.startswith("clone:") and not self._record.voice_cloning:
            raise BackendError("cloning disabled", code="invalid_voice")
        if voice not in self._record.voices and not voice.startswith("clone:"):
            raise BackendError(f"unknown voice: {voice}", code="invalid_voice")
        if language and language not in self._record.languages:
            raise BackendError(
                f"unsupported language: {language}",
                code="unsupported_language",
            )
        half = len(self._pcm) // 2
        yield SynthesisChunk(data=self._pcm[:half], sample_rate=self._sample_rate, seq=0)
        yield SynthesisChunk(
            data=self._pcm[half:], sample_rate=self._sample_rate, seq=1, final=True
        )

    async def cancel(self, kind: CancelKind = "cancel-generation") -> None:
        self.cancelled.append(kind)

    def open_incremental(
        self,
        *,
        voice: str,
        language: str | None = None,
        extras: dict | None = None,
    ):
        """Open an incremental session if the record declares it."""
        validate_extras(self._record.extras, extras, what="fake incremental")
        if self._record.input_streaming != "incremental":
            raise BackendError(
                "fake backend declares no incremental input",
                code="unsupported_capability",
            )
        if voice not in self._record.voices:
            raise BackendError(f"unknown voice: {voice}", code="invalid_voice")
        return FakeIncrementalSession(self._record, voice, self._sample_rate)


class FakeIncrementalSession:
    """Fake bidirectional session: text in, ordered audio deltas out."""

    def __init__(self, record: CapabilityRecord, voice: str, sample_rate: int) -> None:
        self._record = record
        self._voice = voice
        self._sample_rate = sample_rate
        self._buffer = ""
        self._queued: list[SynthesisChunk] = []
        self._seq = 0
        self.cancelled: list[CancelKind] = []
        self.generations = 0

    async def __aenter__(self) -> FakeIncrementalSession:
        return self

    async def __aexit__(self, *exc: object) -> None:
        return None

    async def append_text(self, text: str) -> None:
        self._buffer += text

    async def flush(self) -> None:
        # One chunk per word, then a final marker — ordered by seq.
        words = self._buffer.split()
        for word in words:
            self._queued.append(
                SynthesisChunk(
                    data=word.encode()[:2].ljust(2, b"\x00"),
                    sample_rate=self._sample_rate,
                    seq=self._seq,
                )
            )
            self._seq += 1
        self._queued.append(
            SynthesisChunk(
                data=b"", sample_rate=self._sample_rate, seq=self._seq, final=True
            )
        )
        self._seq += 1
        self._buffer = ""

    async def reuse(self) -> None:
        self.generations += 1
        self._buffer = ""
        self._queued.clear()

    def audio_deltas(self):
        async def _gen():
            while self._queued:
                yield self._queued.pop(0)

        return _gen()

    async def cancel(self, kind: CancelKind = "cancel-generation") -> None:
        self.cancelled.append(kind)
        self._buffer = ""
        self._queued.clear()
