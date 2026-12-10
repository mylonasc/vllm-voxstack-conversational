"""Cohere Transcribe 2.0 batch STT (EIFN-04 reference adapter).

Batch-only engine served by its own image (``vllm/vllm-openai:cohere-asr-v2``,
*not* the stack's vLLM-Omni base) around
``CohereLabs/cohere-transcribe-2.0-vllm``. Speaks the OpenAI
``POST /v1/audio/transcriptions`` contract: ``verbose_json`` word timestamps
plus an optional ``timestamp_granularities`` extra. Explicit ``language`` is
recommended on short clips (vendor guidance, confirmed in spike 002).

Parity note as a ``(repo, revision, quant, image)`` tuple: GGUF Q8_0
(``cstr/cohere-transcribe-2.0-GGUF``) was transcript-identical to BF16 on the
42-clip spike set — quantization is free only when a parity run proves it.
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from typing import Any

import httpx

from app.adapters.base import (
    BackendError,
    CapabilityRecord,
    raise_http_error,
    validate_extras,
)
from app.adapters.openai_audio import OpenAITranscriptionsSTT
from app.adapters.stt import SAMPLE_RATE

MODEL_ID = "CohereLabs/cohere-transcribe-2.0-vllm"


class CohereTranscribeBackend(OpenAITranscriptionsSTT):
    """Cohere Transcribe 2.0 (batch, word timestamps, dedicated image)."""

    name = "cohere-transcribe"
    supports_streaming = False
    supports_word_timestamps = True

    def __init__(self, base_url: str, model: str = "cohere", **kwargs) -> None:
        super().__init__(base_url, model, **kwargs)

    def capabilities(self) -> CapabilityRecord:
        return CapabilityRecord(
            id=f"cohere/{self._model}",
            tasks=("transcribe-batch",),
            input_streaming="complete",
            output_streaming="buffered",
            partials="none",
            turn_ownership="external",
            timestamps="word",
            concurrency="shared-server",
            transports=("http",),
            license="cc-by-nc-4.0",
            extras=("timestamp_granularities",),
            provenance={"model": MODEL_ID, "runtime": "vllm/vllm-openai:cohere-asr-v2"},
        )

    async def transcribe(
        self,
        audio: bytes,
        *,
        sample_rate: int = SAMPLE_RATE,
        language: str | None = None,
        extras: Mapping[str, Any] | None = None,
        **extra: str,
    ):
        from app.adapters.audio import resample_mono

        validate_extras(self.capabilities().extras, extras, what="cohere transcription")
        if sample_rate != SAMPLE_RATE:
            # CPU-bound resampling stays off the event loop (contract §5).
            audio = await asyncio.to_thread(
                resample_mono, audio, sample_rate, SAMPLE_RATE
            )
        data: dict[str, str] = {"model": self._model, "response_format": "verbose_json"}
        if language:
            data["language"] = language
        if extras and extras.get("timestamp_granularities"):
            data["timestamp_granularities[]"] = str(extras["timestamp_granularities"])
        data.update(extra)
        files = {"file": ("audio.pcm", audio, "audio/x-pcm")}

        client = self._client or httpx.AsyncClient()
        close = self._client is None
        try:
            try:
                response = await client.post(
                    self._url,
                    files=files,
                    data=data,
                    headers=self._headers(),
                    timeout=httpx.Timeout(self._timeout),
                )
            except httpx.HTTPError as exc:
                raise BackendError(f"transcription request failed: {exc}") from exc
            if response.status_code != 200:
                raise_http_error(
                    "cohere transcription",
                    status=response.status_code,
                    body=response.text,
                )
            try:
                payload = response.json()
            except ValueError as exc:
                raise BackendError(
                    f"non-JSON transcription response: {response.text[:200]!r}",
                    code="bad_audio",
                ) from exc
            return self._result(payload, language, audio)
        finally:
            if close:
                await client.aclose()

    def _result(self, payload: dict, language: str | None, audio: bytes):
        from app.adapters.base import TranscriptionResult, Word

        words = tuple(
            Word(
                text=str(w.get("word", "")),
                start=float(w.get("start", 0.0)),
                end=float(w.get("end", 0.0)),
            )
            for w in payload.get("words", [])
            if isinstance(w, dict)
        )
        return TranscriptionResult(
            text=str(payload.get("text", "")),
            language=payload.get("language") or language,
            words=words,
            audio_seconds=len(audio) / 2 / SAMPLE_RATE,
        )
