"""faster-whisper baseline STT (established reference for WER comparisons).

SYSTRAN faster-whisper (CTranslate2, MIT) exposes no server; the companion
``engines/faster-whisper/server.py`` wraps ``WhisperModel.transcribe`` in the
OpenAI ``POST /v1/audio/transcriptions`` contract this adapter speaks.
Batch-only; ``verbose_json`` word timestamps come from the decoder when the
server runs with word timestamps enabled. Language passes through — coverage
is deliberately undeclared until a parity run verifies it per checkpoint.
"""

from __future__ import annotations

from app.adapters.base import CapabilityRecord
from app.adapters.openai_audio import OpenAITranscriptionsSTT


class FasterWhisperSTT(OpenAITranscriptionsSTT):
    """faster-whisper batch STT (baseline, CPU-friendly)."""

    name = "faster-whisper"
    supports_streaming = False
    supports_word_timestamps = True

    def capabilities(self) -> CapabilityRecord:
        return CapabilityRecord(
            id=f"whisper/{self._model}",
            tasks=("transcribe-batch",),
            input_streaming="complete",
            output_streaming="buffered",
            partials="none",
            turn_ownership="external",
            timestamps="word",
            concurrency="shared-server",
            transports=("http",),
            license="mit",
            extras=(),
            provenance={"model": "Systran/faster-whisper"},
        )
