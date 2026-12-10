"""Pluggable speech-backend adapters.

The gateway serves exactly one STT model and one TTS model at a time, but the
set of candidate engines keeps growing (Voxtral, Qwen3-TTS, Cohere, Libra,
Granite, ...).  This package defines the integration surface every engine
implements so new models can be benchmarked and adopted without touching the
gateway's request paths:

* :mod:`app.adapters.stt` — :class:`STTBackend` (batch transcription for all
  engines, plus streaming sessions for realtime ones) and
  :class:`STTStreamSession`.
* :mod:`app.adapters.tts` — :class:`TTSBackend` (streaming synthesis).
* :mod:`app.adapters.registry` — name -> backend-class lookup with
  capability flags, so the gateway (or a spike harness) can enumerate what
  each engine supports.

Adapters are pure serving *clients*: they speak an engine's HTTP/WebSocket
API and never load model weights.  The gateway's current behavior is
unchanged — these are additive, and future gateway wiring can delegate to
them.  Tests use in-process fakes (``httpx.MockTransport``,
``tests/conftest.py``'s ``FakeVLLM``); no model downloads or containers.
"""

from __future__ import annotations

from app.adapters.base import (
    BackendError,
    CancelKind,
    CapabilityRecord,
    Segment,
    SynthesisChunk,
    TranscriptionDelta,
    TranscriptionResult,
    VoiceRef,
    Word,
)
from app.adapters.registry import (
    STT_BACKENDS,
    TTS_BACKENDS,
    get_stt_backend,
    get_tts_backend,
    list_stt_backends,
    list_tts_backends,
)
from app.adapters.stt import STTBackend, STTStreamSession
from app.adapters.tts import TTSBackend

__all__ = [
    "BackendError",
    "CancelKind",
    "CapabilityRecord",
    "Segment",
    "STT_BACKENDS",
    "TTS_BACKENDS",
    "STTBackend",
    "STTStreamSession",
    "SynthesisChunk",
    "TTSBackend",
    "TranscriptionDelta",
    "TranscriptionResult",
    "VoiceRef",
    "Word",
    "get_stt_backend",
    "get_tts_backend",
    "list_stt_backends",
    "list_tts_backends",
]
