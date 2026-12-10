"""Adapter for Nemotron streaming ASR behind a batch HTTP endpoint.

nvidia/nemotron-speech-streaming-en-0.6b (NVIDIA Open Model License —
usable commercially per the model card, but not OSI) runs via NeMo or
Transformers (>=5.13, offline + streaming). The spike
(``spikes/007-nemotron-stt/server.py``) wraps Transformers inference in the
OpenAI ``POST /v1/audio/transcriptions`` contract, extended with an optional
``chunk_ms`` field selecting the cache-aware streaming operating point
(80/160/560/1120), which this adapter speaks.

Batch endpoint today (``supports_streaming=False``); chunked streaming is
measured in-process by the spike. The license flag travels in the README,
not the code.
"""

from __future__ import annotations

from app.adapters.base import CapabilityRecord
from app.adapters.openai_audio import OpenAITranscriptionsSTT
from app.adapters.stt import SAMPLE_RATE


class NemotronStreamingSTT(OpenAITranscriptionsSTT):
    """Nemotron streaming ASR (English-only, cache-aware FastConformer-RNNT)."""

    name = "nemotron-streaming"
    supports_streaming = False
    supports_word_timestamps = False

    def __init__(self, *args, chunk_ms: int | None = None, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._chunk_ms = chunk_ms

    def capabilities(self) -> CapabilityRecord:
        return CapabilityRecord(
            id=f"nemotron/{self._model}",
            tasks=("transcribe-batch",),
            input_streaming="complete",
            output_streaming="buffered",
            partials="none",
            turn_ownership="external",
            timestamps="none",
            languages=("en",),
            concurrency="single-lane",
            queue_depth=0,
            transports=("http",),
            license="nvidia-open-model",
            extras=("chunk_ms",),
            provenance={"model": "nvidia/nemotron-speech-streaming-en-0.6b"},
        )

    async def transcribe(  # type: ignore[override]
        self,
        audio: bytes,
        *,
        sample_rate: int = SAMPLE_RATE,
        language: str | None = None,
        chunk_ms: int | None = None,
        extras: dict | None = None,
    ):
        chunk = chunk_ms or self._chunk_ms
        extra: dict[str, str] = {"chunk_ms": str(chunk)} if chunk else {}
        if extras:
            extra.update({k: str(v) for k, v in extras.items()})
        return await super().transcribe(
            audio,
            sample_rate=sample_rate,
            language=language,
            **extra,
        )
