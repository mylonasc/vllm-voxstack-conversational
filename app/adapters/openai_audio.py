"""Adapters for OpenAI-compatible audio HTTP endpoints.

Two shapes, both served today by vLLM behind this stack:

* :class:`OpenAITranscriptionsSTT` — ``POST /v1/audio/transcriptions``
  multipart upload (Cohere Transcribe 2.0, Whisper-style servers). Parses
  ``verbose_json`` word timestamps when requested.
* :class:`OpenAISpeechTTS` — ``POST /v1/audio/speech`` JSON body
  (Qwen3-TTS via vLLM-Omni). Buffered WAV and ``stream: true`` SSE
  (base64-PCM ``data:`` frames) both normalize to raw-PCM
  :class:`~app.adapters.base.SynthesisChunk`.
"""

from __future__ import annotations

import asyncio
import base64
import json
from collections.abc import AsyncIterator

import httpx

from app.adapters.audio import parse_wav_header
from app.adapters.base import (
    BackendError,
    CapabilityRecord,
    SynthesisChunk,
    TranscriptionResult,
    Word,
    raise_http_error,
    validate_extras,
)
from app.adapters.stt import SAMPLE_RATE


def _raise_for_status(response: httpx.Response, *, what: str) -> None:
    if response.status_code == 200:
        return
    raise_http_error(what, status=response.status_code, body=response.text)


class OpenAITranscriptionsSTT:
    """Batch STT behind the OpenAI audio-transcriptions API."""

    name = "openai-transcriptions"
    supports_streaming = False
    supports_word_timestamps = True

    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        api_key: str | None = None,
        timeout: float = 600.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._url = base_url.rstrip("/") + "/v1/audio/transcriptions"
        self._model = model
        self._api_key = api_key
        self._timeout = timeout
        self._client = client

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._api_key}"} if self._api_key else {}

    def open_stream(self, **kwargs):  # type: ignore[no-untyped-def]
        """Batch-only endpoint: streaming is not supported."""
        raise BackendError(f"{self.name} does not support streaming")

    def capabilities(self) -> CapabilityRecord:
        return CapabilityRecord(
            id=f"openai/{self._model}",
            tasks=("transcribe-batch",),
            input_streaming="complete",
            output_streaming="buffered",
            partials="none",
            turn_ownership="external",
            timestamps="word",
            concurrency="shared-server",
            transports=("http",),
        )

    async def warm(self) -> None:
        return None

    async def transcribe(
        self,
        audio: bytes,
        *,
        sample_rate: int = SAMPLE_RATE,
        language: str | None = None,
        prompt: str | None = None,
        extras: dict | None = None,
        **extra: str,
    ) -> TranscriptionResult:
        validate_extras(self.capabilities().extras, extras, what="transcription")
        from app.adapters.audio import resample_mono

        if sample_rate != SAMPLE_RATE:
            # CPU-bound resampling stays off the event loop (contract §5).
            audio = await asyncio.to_thread(
                resample_mono, audio, sample_rate, SAMPLE_RATE
            )
        data: dict[str, str] = {"model": self._model, "response_format": "verbose_json"}
        if language:
            data["language"] = language
        if prompt:
            data["prompt"] = prompt
        if extras:
            data.update({k: str(v) for k, v in extras.items()})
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
            _raise_for_status(response, what="transcription")
            try:
                payload = response.json()
            except ValueError as exc:
                raise BackendError(
                    f"non-JSON transcription response: {response.text[:200]!r}"
                ) from exc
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
        finally:
            if close:
                await client.aclose()


class OpenAISpeechTTS:
    """TTS behind the OpenAI audio-speech API (buffered or SSE streaming)."""

    name = "openai-speech"
    supports_streaming = True
    supports_voice_cloning = False
    voices: tuple[str, ...] = ()

    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        api_key: str | None = None,
        timeout: float = 300.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._url = base_url.rstrip("/") + "/v1/audio/speech"
        self._model = model
        self._api_key = api_key
        self._timeout = timeout
        self._client = client

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._api_key}"} if self._api_key else {}

    def capabilities(self) -> CapabilityRecord:
        return CapabilityRecord(
            id=f"openai/{self._model}",
            tasks=("synthesize",),
            input_streaming="complete",
            output_streaming="generation-streaming",
            partials="native",
            turn_ownership="external",
            concurrency="shared-server",
            transports=("http",),
        )

    async def warm(self) -> None:
        return None

    async def synthesize(
        self,
        text: str,
        *,
        voice: str,
        language: str | None = None,
        extras: dict | None = None,
    ) -> AsyncIterator[SynthesisChunk]:
        validate_extras(self.capabilities().extras, extras, what="synthesis")
        payload: dict = {
            "model": self._model,
            "input": text,
            "voice": voice,
            "response_format": "wav",
            "stream": True,
        }
        if language:
            payload["language"] = language

        client = self._client or httpx.AsyncClient()
        close = self._client is None
        try:
            try:
                async with client.stream(
                    "POST",
                    self._url,
                    json=payload,
                    headers=self._headers(),
                    timeout=httpx.Timeout(self._timeout),
                ) as response:
                    _raise_for_status(response, what="synthesis")
                    content_type = response.headers.get("content-type", "")
                    if "text/event-stream" in content_type:
                        async for chunk in self._iter_sse(response):
                            yield chunk
                    else:
                        body = await response.aread()
                        header = parse_wav_header(body)
                        if header is None:
                            raise BackendError("synthesis response is not WAV")
                        rate, _, offset = header
                        yield SynthesisChunk(
                            data=body[offset:], sample_rate=rate, final=True
                        )
            except BackendError:
                raise
            except httpx.HTTPError as exc:
                raise BackendError(f"synthesis request failed: {exc}") from exc
        finally:
            if close:
                await client.aclose()

    async def _raw_chunks(self, response: httpx.Response) -> AsyncIterator[bytes]:
        """Yield raw body bytes whether or not the transport streams.

        Real servers stream via ``aiter_raw``.  In-process test doubles
        (``httpx.MockTransport``) hand back an already-loaded response, in
        which case the content is replayed in slices.
        """
        if response.is_stream_consumed:
            body = response.content
            for offset in range(0, len(body), 65536):
                yield body[offset : offset + 65536]
            return
        async for chunk in response.aiter_raw():
            if chunk:
                yield chunk

    async def _iter_sse(
        self, response: httpx.Response
    ) -> AsyncIterator[SynthesisChunk]:
        pending = b""
        decoded = b""
        header_len: int | None = None
        rate = 24000

        def feed(audio: bytes) -> list[SynthesisChunk]:
            nonlocal decoded, header_len, rate
            if header_len is None:
                decoded += audio
                parsed = parse_wav_header(decoded)
                if parsed is None:
                    return []
                rate, _, header_len = parsed
                remainder = decoded[header_len:]
                decoded = b""
                return (
                    [SynthesisChunk(data=remainder, sample_rate=rate)]
                    if remainder
                    else []
                )
            return [SynthesisChunk(data=audio, sample_rate=rate)]

        async for raw in self._raw_chunks(response):
            pending += raw
            while b"\n\n" in pending:
                frame, pending = pending.split(b"\n\n", 1)
                audio = self._sse_audio(frame)
                if audio:
                    for chunk in feed(audio):
                        yield chunk
        if pending:
            audio = self._sse_audio(pending)
            if audio:
                for chunk in feed(audio):
                    yield chunk

    @staticmethod
    def _sse_audio(frame: bytes) -> bytes | None:
        line = next((ln for ln in frame.splitlines() if ln.startswith(b"data:")), None)
        if line is None:
            return None
        try:
            event = json.loads(line[5:].strip())
        except ValueError:
            return None
        encoded = event.get("audio") or ""
        if not encoded:
            return None
        try:
            return base64.b64decode(encoded)
        except ValueError:
            return None
