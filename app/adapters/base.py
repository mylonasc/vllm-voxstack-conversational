"""Shared value types and errors for speech-backend adapters.

Realtime-first: deltas are typed semantics, not wire framing. An STT delta
is a revisable partial hypothesis (segment id + finality + revision); a TTS
delta is an ordered audio chunk (seq + final). HTTP/SSE, WebSocket, gRPC and
in-process servers all map to these types; adapters translate, never expose
engine wire directly.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, NoReturn

ErrorCode = Literal[
    "invalid_voice",
    "unsupported_language",
    "unsupported_capability",
    "audio_too_long",
    "bad_audio",
    "engine_loading",
    "engine_overloaded",
    "upstream_timeout",
    "internal",
]

CancelKind = Literal[
    "clear-input",
    "cancel-generation",
    "discard-unplayed",
    "truncate-history",
    "reset-session",
]


class BackendError(RuntimeError):
    """Raised when a speech backend cannot serve a request.

    Transport failures, non-2xx responses, protocol violations and
    unsupported operations all surface as this (or a subclass), so callers
    only catch one type. ``code``/``retryable`` are optional so existing
    ``raise BackendError(msg)`` call sites keep working; new code should
    pass a closed error code from the epic §4.5 taxonomy.
    """

    def __init__(
        self,
        message: str = "",
        *,
        code: ErrorCode | str = "internal",
        retryable: bool = False,
        upstream_status: int | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.retryable = retryable
        self.upstream_status = upstream_status


def validate_extras(
    declared: tuple[str, ...] | list[str],
    extras: Mapping[str, Any] | None,
    *,
    what: str = "request",
) -> None:
    """Reject undeclared engine-specific fields before dispatch.

    Unknown-and-undeclared → ``BackendError(unsupported_capability)`` (HTTP
    422 at the gateway). This is the reference implementation; every adapter
    calls it at the top of ``transcribe``/``synthesize``/``open_stream``.
    """
    if not extras:
        return
    allowed = set(declared)
    unknown = [k for k in extras if k not in allowed]
    if unknown:
        raise BackendError(
            f"{what} declares no support for extras: {', '.join(sorted(unknown))}",
            code="unsupported_capability",
            retryable=False,
        )


_CLOSED_CODES = (
    "invalid_voice",
    "unsupported_language",
    "unsupported_capability",
    "audio_too_long",
    "bad_audio",
    "engine_loading",
    "engine_overloaded",
    "upstream_timeout",
    "internal",
)


def _typed_envelope(body: str) -> tuple[str, str, bool] | None:
    """Extract a closed-set error envelope from a response body, if present."""
    try:
        payload = json.loads(body)
    except ValueError:
        return None
    if not isinstance(payload, dict):
        return None
    code = payload.get("code")
    if code not in _CLOSED_CODES:
        return None
    message = payload.get("message")
    return code, str(message) if message else "", bool(payload.get("retryable"))


def raise_http_error(what: str, *, status: int, body: str) -> NoReturn:
    """Map an HTTP failure to the closed error taxonomy (contract §4.5).

    A server-sent typed envelope (``{"message","code","retryable"}`` with a
    closed-set code) is trusted over the status-code heuristic — otherwise a
    generic mapping would clobber e.g. the engine's own
    ``unsupported_language`` into ``bad_audio``.
    """
    snippet = body[:300]
    envelope = _typed_envelope(body)
    if envelope is not None:
        code, message, retryable = envelope
        raise BackendError(
            message or f"{what} failed: HTTP {status}: {snippet!r}",
            code=code,
            retryable=retryable,
            upstream_status=status,
        )
    if status == 400:
        raise BackendError(f"{what} failed: HTTP 400: {snippet!r}", code="bad_audio")
    if status == 413:
        raise BackendError(
            f"{what} failed: HTTP 413: {snippet!r}", code="audio_too_long"
        )
    if status == 429:
        raise BackendError(
            f"{what} failed: HTTP 429: {snippet!r}",
            code="engine_overloaded",
            retryable=True,
            upstream_status=status,
        )
    if status == 503:
        raise BackendError(
            f"{what} failed: HTTP 503: {snippet!r}",
            code="engine_loading",
            retryable=True,
            upstream_status=status,
        )
    if status == 504:
        raise BackendError(
            f"{what} failed: HTTP 504: {snippet!r}",
            code="upstream_timeout",
            retryable=True,
            upstream_status=status,
        )
    raise BackendError(
        f"{what} failed: HTTP {status}: {snippet!r}",
        code="internal",
        upstream_status=status,
    )


@dataclass(frozen=True)
class Word:
    """One transcribed word with second-granularity timestamps."""

    text: str
    start: float
    end: float


@dataclass(frozen=True)
class Segment:
    """One structured transcript segment: the unit of revision.

    Deltas carry ``segment_id`` + ``revision``; a higher revision replaces
    the segment text. ``is_final`` marks end-of-turn stability. Speaker and
    language are optional and omitted when the backend cannot provide them.
    """

    id: str
    text: str
    start: float = 0.0
    end: float = 0.0
    speaker: str | None = None
    language: str | None = None
    is_final: bool = False
    revision: int = 0


@dataclass(frozen=True)
class TranscriptionDelta:
    """One revisable STT partial: never assumed append-only."""

    text: str
    segment_id: str = ""
    revision: int = 0
    is_final: bool = False
    language: str | None = None


@dataclass(frozen=True)
class VoiceRef:
    """Discriminated voice conditioning (wire stays ``voice: str``).

    ``kind`` mirrors the capability ``voice_ref_kinds``: ``name`` (catalog),
    ``clone`` (``clone:<id>`` from ``POST /v1/voices``), ``audio`` (inline
    reference prompt), ``audio+transcript``, ``cached`` (server-side state),
    ``text`` (natural-language design), ``intrinsic`` (model-owned voice).
    Only ``name``/``clone`` are required for conformance; the rest travel
    through ``extras`` when declared.
    """

    kind: str
    value: str


@dataclass(frozen=True)
class CapabilityRecord:
    """Versioned, deployment-specific capability profile (epic §4.4, v0.2).

    Four provenance levels stay distinct: model-level (what the weights can
    do), runtime-level (what the server image exposes), deployment-level
    (what this container enables) and verified (what conformance observed).
    """

    id: str
    version: str = "0.2"
    tasks: tuple[str, ...] = ()
    input_streaming: str = "complete"  # complete|segmented|incremental
    output_streaming: str = "buffered"  # buffered|delivery-chunked|generation-streaming
    partials: str = "none"  # native|revised|none
    turn_ownership: str = "external"  # external|model|continuous
    overlap: bool = False
    timestamps: str = "none"  # none|word|segment
    languages: tuple[str, ...] = ()
    voices: tuple[str, ...] = ()
    voice_cloning: bool = False
    voice_ref_kinds: tuple[str, ...] = ("name",)
    concurrency: str = "shared-server"  # shared-server|single-lane
    queue_depth: int = 0
    session_affinity: bool = False
    transports: tuple[str, ...] = ()
    license: str = ""
    extras: tuple[str, ...] = ()
    provenance: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "version": self.version,
            "tasks": list(self.tasks),
            "input_streaming": self.input_streaming,
            "output_streaming": self.output_streaming,
            "partials": self.partials,
            "turn_ownership": self.turn_ownership,
            "overlap": self.overlap,
            "timestamps": self.timestamps,
            "languages": list(self.languages),
            "voices": list(self.voices),
            "voice_cloning": self.voice_cloning,
            "voice_ref_kinds": list(self.voice_ref_kinds),
            "concurrency": self.concurrency,
            "queue_depth": self.queue_depth,
            "session_affinity": self.session_affinity,
            "transports": list(self.transports),
            "license": self.license,
            "extras": list(self.extras),
            "provenance": dict(self.provenance),
        }


@dataclass(frozen=True)
class TranscriptionResult:
    """Batch (or finalized streaming) transcription."""

    text: str
    language: str | None = None
    words: tuple[Word, ...] = ()
    audio_seconds: float | None = None
    segments: tuple[Segment, ...] = ()


@dataclass(frozen=True)
class SynthesisChunk:
    """One piece of synthesized audio: always raw PCM16 mono samples.

    TTS delta: ``seq`` orders chunks within a turn; the last has
    ``final=True``. Adapters strip engine framing; chunks are always raw PCM.
    """

    data: bytes
    sample_rate: int
    channels: int = 1
    sample_width: int = 2
    final: bool = False
    seq: int = 0


@dataclass(frozen=True)
class BackendInfo:
    """Registry row describing one backend's capabilities."""

    name: str
    task: str
    supports_streaming: bool
    supports_word_timestamps: bool = False
    supports_voice_cloning: bool = False
    voices: tuple[str, ...] = field(default_factory=tuple)
