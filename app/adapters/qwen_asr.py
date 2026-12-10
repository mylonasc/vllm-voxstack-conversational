"""Adapter for Qwen3-ASR behind a batch HTTP endpoint.

Qwen/Qwen3-ASR-1.7B-hf (Apache-2.0, Qwen3-Omni foundation) runs via
Transformers (``AutoModelForMultimodalLM`` + ``apply_transcription_request``)
with no official server.  The spike (``spikes/005-qwen3-asr/server.py``)
wraps it in the OpenAI ``POST /v1/audio/transcriptions`` contract, extended
with optional ``language`` and ``prompt`` (hotwords/context) fields, which
this adapter speaks.  A constructor-level ``prompt`` covers the agent-loop
vocabulary use case without changing the shared STT interface.
"""

from __future__ import annotations

from app.adapters.base import CapabilityRecord
from app.adapters.openai_audio import OpenAITranscriptionsSTT
from app.adapters.stt import SAMPLE_RATE


class Qwen3ASRSTT(OpenAITranscriptionsSTT):
    """Qwen3-ASR batch STT (unified streaming/offline weights, batch use)."""

    name = "qwen3-asr"
    supports_streaming = False
    supports_word_timestamps = False

    def __init__(self, *args, prompt: str | None = None, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._prompt = prompt

    def capabilities(self) -> CapabilityRecord:
        return CapabilityRecord(
            id=f"qwen3-asr/{self._model}",
            tasks=("transcribe-batch",),
            input_streaming="complete",
            output_streaming="buffered",
            partials="none",
            turn_ownership="external",
            timestamps="none",
            concurrency="shared-server",
            transports=("http",),
            license="apache-2.0",
            extras=(),
            provenance={"model": "Qwen/Qwen3-ASR-1.7B-hf"},
        )

    async def transcribe(  # type: ignore[override]
        self,
        audio: bytes,
        *,
        sample_rate: int = SAMPLE_RATE,
        language: str | None = None,
        prompt: str | None = None,
        extras: dict | None = None,
    ):
        return await super().transcribe(
            audio,
            sample_rate=sample_rate,
            language=language,
            prompt=prompt or self._prompt,
            extras=extras,
        )
