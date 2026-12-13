"""Name -> backend lookup for speech engines.

Adding a model is two lines: implement :class:`STTBackend` /
:class:`TTSBackend` in a new module, then register it here.  Callers
(gateway wiring, spike harnesses) branch on capability records, never on
model ids — the only model-id matching in the codebase lives in
:func:`infer_stt_backend` / :func:`infer_tts_backend` below, so routing
stays centralized in this registry.
"""

from __future__ import annotations

from typing import Any

from app.adapters.base import BackendError, BackendInfo, CapabilityRecord
from app.adapters.cohere import CohereTranscribeBackend
from app.adapters.granite import GraniteCTCSTT
from app.adapters.kyutai import KyutaiSTT
from app.adapters.libra import LibraTTSAdapter
from app.adapters.nemotron import NemotronStreamingSTT
from app.adapters.openai_audio import OpenAISpeechTTS, OpenAITranscriptionsSTT
from app.adapters.pocket import PocketTTSAdapter
from app.adapters.qwen_asr import Qwen3ASRSTT
from app.adapters.qwen_tts import Qwen3TTSBackend
from app.adapters.stt import STTBackend
from app.adapters.tts import TTSBackend
from app.adapters.voxtral import VoxtralRealtimeSTT
from app.adapters.whisper import FasterWhisperSTT

STT_BACKENDS: dict[str, type[STTBackend]] = {
    "voxtral-realtime": VoxtralRealtimeSTT,
    "openai-transcriptions": OpenAITranscriptionsSTT,
    "cohere-transcribe": CohereTranscribeBackend,
    "granite-ctc": GraniteCTCSTT,
    "qwen3-asr": Qwen3ASRSTT,
    "nemotron-streaming": NemotronStreamingSTT,
    "faster-whisper": FasterWhisperSTT,
    "kyutai-stt": KyutaiSTT,
}

TTS_BACKENDS: dict[str, type[TTSBackend]] = {
    "openai-speech": OpenAISpeechTTS,
    "qwen3-tts": Qwen3TTSBackend,
    "libra-tts": LibraTTSAdapter,
    "pocket-tts": PocketTTSAdapter,
}


def get_stt_backend(name: str, **kwargs) -> STTBackend:
    """Instantiate the STT backend ``name`` (e.g. ``VoxtralRealtimeSTT(...)``)."""
    try:
        factory = STT_BACKENDS[name]
    except KeyError:
        known = ", ".join(sorted(STT_BACKENDS)) or "none"
        raise BackendError(f"unknown STT backend {name!r} (known: {known})") from None
    return factory(**kwargs)


def get_tts_backend(name: str, **kwargs) -> TTSBackend:
    """Instantiate the TTS backend ``name``."""
    try:
        factory = TTS_BACKENDS[name]
    except KeyError:
        known = ", ".join(sorted(TTS_BACKENDS)) or "none"
        raise BackendError(f"unknown TTS backend {name!r} (known: {known})") from None
    return factory(**kwargs)


def list_stt_backends() -> list[BackendInfo]:
    """Capability rows for every registered STT backend."""
    return [
        BackendInfo(
            name=name,
            task="stt",
            supports_streaming=bool(getattr(backend, "supports_streaming", False)),
            supports_word_timestamps=bool(
                getattr(backend, "supports_word_timestamps", False)
            ),
        )
        for name, backend in sorted(STT_BACKENDS.items())
    ]


def list_tts_backends() -> list[BackendInfo]:
    """Capability rows for every registered TTS backend."""
    return [
        BackendInfo(
            name=name,
            task="tts",
            supports_streaming=bool(getattr(backend, "supports_streaming", False)),
            supports_voice_cloning=bool(
                getattr(backend, "supports_voice_cloning", False)
            ),
            voices=tuple(getattr(backend, "voices", ())),
        )
        for name, backend in sorted(TTS_BACKENDS.items())
    ]


def match_capabilities(
    records: list[CapabilityRecord], task: str, **requires: Any
) -> list[CapabilityRecord]:
    """Select capability records by task plus required attributes.

    ``requires`` values match by equality, or by membership when the record
    attribute is a tuple/list (e.g. ``transports="websocket"`` matches a
    record whose transports include it). Pure function: no model ids.
    """
    matched = [record for record in records if task in record.tasks]
    for attr, want in requires.items():
        kept = []
        for record in matched:
            have = getattr(record, attr, None)
            if isinstance(have, (tuple, list)):
                if want in have:
                    kept.append(record)
            elif have == want:
                kept.append(record)
        matched = kept
    return matched


def infer_stt_backend(model: str, base_url: str, **kwargs: Any) -> STTBackend:
    """Instantiate the STT backend class for a configured model id.

    Centralized fallback chain: specific families first, generic
    OpenAI-compatible last. The only model-id matching in the codebase.
    """
    low = model.lower()
    if "cohere" in low:
        return CohereTranscribeBackend(base_url, model, **kwargs)
    if "nemotron" in low:
        return NemotronStreamingSTT(base_url, model, **kwargs)
    if "kyutai" in low or "delayed-stream" in low:
        return KyutaiSTT(base_url, model, **kwargs)
    if "granite" in low or "turboctc" in low:
        return GraniteCTCSTT(base_url, model, **kwargs)
    if "qwen" in low and "asr" in low:
        return Qwen3ASRSTT(base_url, model, **kwargs)
    if "whisper" in low:
        return FasterWhisperSTT(base_url, model, **kwargs)
    if "voxtral" in low or "realtime" in low or "mistral" in low:
        return VoxtralRealtimeSTT(base_url, model, **kwargs)
    return OpenAITranscriptionsSTT(base_url, model, **kwargs)


def infer_tts_backend(model: str, base_url: str, **kwargs: Any) -> TTSBackend:
    """Instantiate the TTS backend class for a configured model id.

    Centralized fallback chain: specific families first, generic
    OpenAI-compatible last. The only model-id matching in the codebase.
    """
    low = model.lower()
    if "qwen" in low:
        return Qwen3TTSBackend(base_url, model, **kwargs)
    if "libra" in low or "ekam" in low:
        return LibraTTSAdapter(base_url, model, **kwargs)
    if "pocket" in low or "kyutai" in low:
        return PocketTTSAdapter(base_url, model, **kwargs)
    return OpenAISpeechTTS(base_url, model, **kwargs)
