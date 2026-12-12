"""Batch-native dispatch invariant (QW7, honest scope).

The epic (§4.1) says batch dispatches natively to
``POST /v1/audio/transcriptions`` — never by replaying through a realtime
socket. The incumbent Voxtral engine is the sanctioned exception: it has no
batch endpoint, so ``VoxtralRealtimeSTT.transcribe`` goes via its realtime
socket by design. Every other STT adapter must be batch-native.

This locks the rule in both directions:
* batch-native adapters: no websocket/realtime imports, streaming refused,
  transcribe POSTs to the transcriptions endpoint;
* ``transcribe_pcm16_wav`` (the shared gateway entry point) forwards to
  ``backend.transcribe`` with resampled PCM and never touches a socket.
"""

from __future__ import annotations

import inspect

import pytest

from app.adapters.base import BackendError
from app.adapters.cohere import CohereTranscribeBackend
from app.adapters.granite import GraniteCTCSTT
from app.adapters.nemotron import NemotronStreamingSTT
from app.adapters.openai_audio import OpenAITranscriptionsSTT
from app.adapters.qwen_asr import Qwen3ASRSTT
from app.adapters.voxtral import VoxtralRealtimeSTT
from app.adapters.whisper import FasterWhisperSTT

pytestmark = pytest.mark.anyio

BATCH_NATIVE = [
    OpenAITranscriptionsSTT,
    FasterWhisperSTT,
    GraniteCTCSTT,
    NemotronStreamingSTT,
    Qwen3ASRSTT,
    CohereTranscribeBackend,
]

FORBIDDEN_TOKENS = ("realtime", "websocket", "open_upstream", "connect", "voxtral")


def test_batch_native_adapters_refuse_streaming() -> None:
    for cls in BATCH_NATIVE:
        assert cls.supports_streaming is False, cls.__name__
        backend = cls.__new__(cls)  # open_stream must fail before any I/O
        with pytest.raises(BackendError):
            backend.open_stream()


def test_batch_native_transcribe_has_no_realtime_path() -> None:
    """Static guard: batch transcribe must not reference realtime machinery."""
    for cls in BATCH_NATIVE:
        source = inspect.getsource(cls.transcribe)
        # Cohere overrides transcribe but still POSTs natively; the base
        # posts via httpx — either way no realtime tokens may appear.
        lowered = source.lower()
        hits = [tok for tok in FORBIDDEN_TOKENS if tok in lowered]
        assert not hits, f"{cls.__name__}.transcribe references {hits}"
        # And the endpoint URL is the batch one (walk the MRO: subclasses
        # override __init__ without repeating the URL).
        chunks = []
        for base in cls.__mro__:
            init = base.__dict__.get("__init__")
            if init is None:
                continue
            try:
                chunks.append(inspect.getsource(init))
            except (OSError, TypeError):
                continue
        assert any("/v1/audio/transcriptions" in c for c in chunks), (
            f"{cls.__name__}: no batch endpoint in MRO __init__ chain"
        )


def test_voxtral_is_the_documented_realtime_exception() -> None:
    """Voxtral has no batch endpoint; realtime-backed transcribe is by design."""
    assert VoxtralRealtimeSTT.supports_streaming is True
    source = inspect.getsource(VoxtralRealtimeSTT.transcribe)
    assert "open_stream" in source, (
        "Voxtral transcribe must go via its realtime session (no batch endpoint)"
    )


async def test_transcribe_pcm16_wav_dispatches_natively() -> None:
    """The shared WAV entry point forwards PCM to backend.transcribe."""
    import io
    import wave

    from app.adapters.stt import transcribe_pcm16_wav

    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(8000)  # off-rate forces the resample path
        wav.writeframes(b"\x00\x01" * 8000)
    payload = buffer.getvalue()

    calls: list = []

    class RecordingBackend:
        async def transcribe(self, audio, *, sample_rate=None, language=None):
            calls.append((audio, sample_rate, language))
            from app.adapters.base import TranscriptionResult

            return TranscriptionResult(text="ok", language="en")

    result = await transcribe_pcm16_wav(
        RecordingBackend(), payload, language="en"  # type: ignore[arg-type]
    )
    assert result.text == "ok"
    assert len(calls) == 1
    audio, rate, language = calls[0]
    assert rate == 16000, "must resample to the gateway PCM convention"
    assert language == "en"
    assert len(audio) == 16000 * 2, "1s @8kHz mono16 -> 1s @16kHz mono16 (32000 B)"
