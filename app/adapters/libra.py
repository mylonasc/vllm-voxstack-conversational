"""Adapter for Libra-TTS served behind an OpenAI-compatible SSE endpoint.

Libra-TTS (Ekam/Libra-TTS, Apache-2.0) ships as a Python library with
MLX/CUDA/ONNX backends and no server of its own.  The spike
(``spikes/003-libra-tts/server.py``) wraps it in a minimal endpoint:

``POST /v1/audio/speech`` with ``{"model", "input", "voice", "language",
"style", "response_format": "pcm", "stream": true}`` emits SSE frames
``data: {"audio": "<base64 pcm16 mono>", "sample_rate": <hz>}`` and a
terminal ``data: [DONE]``.

This adapter speaks that contract and normalizes every frame to raw-PCM
:class:`~app.adapters.base.SynthesisChunk`.
"""

from __future__ import annotations

import base64
import json
from collections.abc import AsyncIterator

import httpx

from app.adapters.base import (
    BackendError,
    CapabilityRecord,
    SynthesisChunk,
    raise_http_error,
    validate_extras,
)
from app.adapters.lane import SingleLaneExecutor

LIBRA_VOICES = ("nina", "sofia", "aliya", "maya", "omar", "jon", "bob", "sam")


class LibraTTSAdapter:
    """Libra-TTS TTS engine (fixed 8-voice catalog, 12 styles)."""

    name = "libra-tts"
    supports_streaming = True
    supports_voice_cloning = False
    voices = LIBRA_VOICES

    def __init__(
        self,
        base_url: str,
        model: str = "libra-tts",
        *,
        api_key: str | None = None,
        timeout: float = 300.0,
        max_queue: int = 4,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._url = base_url.rstrip("/") + "/v1/audio/speech"
        self._model = model
        self._api_key = api_key
        self._timeout = timeout
        self._lane = SingleLaneExecutor(queue_depth=max_queue)
        self._client = client

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._api_key}"} if self._api_key else {}

    def capabilities(self) -> CapabilityRecord:
        return CapabilityRecord(
            id=f"libra/{self._model}",
            tasks=("synthesize",),
            input_streaming="complete",
            output_streaming="delivery-chunked",
            partials="none",
            turn_ownership="external",
            concurrency="single-lane",
            queue_depth=self._lane.depth,
            transports=("http",),
            voices=self.voices,
            voice_ref_kinds=("name",),
            license="apache-2.0",
            extras=("style",),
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
        validate_extras(self.capabilities().extras, extras, what="libra synthesis")
        payload: dict = {
            "model": self._model,
            "input": text,
            "voice": voice,
            "response_format": "pcm",
            "stream": True,
        }
        if language:
            payload["language"] = language
        if extras and isinstance(extras.get("style"), str):
            payload["style"] = extras["style"]
        # Single-lane: CUDA graphs are not thread-safe under concurrent
        # synthesize() calls; excess turns fail fast with engine_overloaded.
        async with self._lane.slot():
            async for chunk in self._generate(payload):
                yield chunk

    async def _generate(self, payload: dict) -> AsyncIterator[SynthesisChunk]:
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
                    if response.status_code != 200:
                        raise_http_error(
                            "libra synthesis",
                            status=response.status_code,
                            body=response.text,
                        )
                    async for chunk in self._iter_frames(response):
                        yield chunk
            except BackendError:
                raise
            except httpx.HTTPError as exc:
                raise BackendError(f"libra synthesis request failed: {exc}") from exc
        finally:
            if close:
                await client.aclose()

    async def _iter_frames(
        self, response: httpx.Response
    ) -> AsyncIterator[SynthesisChunk]:
        pending = b""
        async for raw in self._raw_chunks(response):
            pending += raw
            while b"\n\n" in pending:
                frame, pending = pending.split(b"\n\n", 1)
                chunk = self._parse_frame(frame)
                if chunk is not None:
                    yield chunk
        if pending.strip():
            chunk = self._parse_frame(pending)
            if chunk is not None:
                yield chunk

    async def _raw_chunks(self, response: httpx.Response) -> AsyncIterator[bytes]:
        if response.is_stream_consumed:  # test doubles (MockTransport)
            body = response.content
            for offset in range(0, len(body), 65536):
                yield body[offset : offset + 65536]
            return
        async for chunk in response.aiter_raw():
            if chunk:
                yield chunk

    @staticmethod
    def _parse_frame(frame: bytes) -> SynthesisChunk | None:
        line = next((ln for ln in frame.splitlines() if ln.startswith(b"data:")), None)
        if line is None:
            return None
        text = line[5:].strip()
        if text == b"[DONE]":
            return SynthesisChunk(data=b"", sample_rate=0, final=True)
        try:
            event = json.loads(text)
        except ValueError:
            return None
        encoded = event.get("audio") or ""
        if not encoded:
            return None
        try:
            pcm = base64.b64decode(encoded)
        except ValueError:
            return None
        return SynthesisChunk(
            data=pcm, sample_rate=int(event.get("sample_rate", 24000))
        )
