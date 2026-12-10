"""Name -> backend lookup for speech engines.

Adding a model is two lines: implement :class:`STTBackend` /
:class:`TTSBackend` in a new module, then register it here.  Callers
(gateway wiring, spike harnesses) branch on capability flags from
:meth:`list_stt_backends` / :meth:`list_tts_backends`, never on model ids.
"""

from __future__ import annotations

from app.adapters.base import BackendError, BackendInfo
from app.adapters.cohere import CohereTranscribeBackend
from app.adapters.granite import GraniteCTCSTT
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
