"""Adapter for Pocket TTS behind an OpenAI-compatible SSE endpoint.

kyutai/pocket-tts (CC-BY-4.0, 100M, CPU-first) ships a Python library and a
`pocket-tts serve` web UI but no OpenAI-compatible streaming server. The
spike (``spikes/006-pocket-tts/server.py``) wraps ``TTSModel.generate_audio``
in the SSE contract below, which this adapter speaks:

``POST /v1/audio/speech`` with ``{"model", "input", "voice", "language",
"response_format": "pcm", "stream": true}`` emits SSE
``data: {"audio": "<base64 pcm16 mono>", "sample_rate": <hz>}`` frames and a
terminal ``data: [DONE]``.

``voice`` is a pre-made voice name or an ``hf://``/local audio-prompt path
for cloning; the adapter passes it through untouched.
"""

from __future__ import annotations

import base64
import json
from collections.abc import AsyncIterator

import httpx

from app.adapters.base import (
    BackendError,
    SynthesisChunk,
    raise_http_error,
    validate_extras,
)
from app.adapters.lane import SingleLaneExecutor

POCKET_VOICES = ("alba", "anna", "estelle", "giovanni", "lola", "juergen", "rafael")


class PocketTTSAdapter:
    """Pocket TTS (CPU-first, pre-made voices + audio-prompt cloning)."""

    name = "pocket-tts"
    supports_streaming = True
    supports_voice_cloning = True
    voices = POCKET_VOICES

    def __init__(
        self,
        base_url: str,
        model: str = "pocket-tts",
        *,
        api_key: str | None = None,
        timeout: float = 600.0,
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

    def capabilities(self):  # type: ignore[no-untyped-def]
        from app.adapters.base import CapabilityRecord

        return CapabilityRecord(
            id=f"pocket/{self._model}",
            tasks=("synthesize",),
            input_streaming="complete",
            output_streaming="generation-streaming",
            partials="native",
            turn_ownership="external",
            concurrency="single-lane",
            queue_depth=self._lane.depth,
            transports=("http",),
            voices=self.voices,
            voice_cloning=True,
            voice_ref_kinds=("name", "audio", "clone"),
            license="cc-by-4.0",
            extras=(),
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
        validate_extras(self.capabilities().extras, extras, what="pocket synthesis")
        self._check_voice(voice)
        payload: dict = {
            "model": self._model,
            "input": text,
            "voice": voice,
            "response_format": "pcm",
            "stream": True,
        }
        if language:
            payload["language"] = language
        # Single-lane: the model is not thread-safe, so concurrent turns
        # serialize here; excess turns fail fast with engine_overloaded.
        async with self._lane.slot():
            async for chunk in self._generate(payload):
                yield chunk

    def _check_voice(self, voice: str) -> None:
        """Reject unknown voices before the engine is called (contract §4.2).

        Accepts catalog names, ``clone:`` references (cloning is declared),
        and audio-prompt references (``hf://`` or local audio paths), which
        only the server can resolve. Anything else is a typo like ``Chelsie``
        and fails fast instead of dying server-side.
        """
        known = {v.lower() for v in self.voices}
        if voice.lower() in known:
            return
        if voice.startswith("clone:"):
            if self._record_voice_cloning():
                return
            raise BackendError("voice cloning is disabled", code="invalid_voice")
        if voice.startswith(("hf://", "/", "./", "../")) or voice.lower().endswith(
            (".wav", ".mp3", ".flac", ".ogg", ".m4a")
        ):
            return
        raise BackendError(f"unknown pocket voice: {voice!r}", code="invalid_voice")

    def _record_voice_cloning(self) -> bool:
        try:
            return bool(self.capabilities().voice_cloning)
        except Exception:
            return self.supports_voice_cloning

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
                            "pocket synthesis",
                            status=response.status_code,
                            body=response.text,
                        )
                    from dataclasses import replace

                    seq = 0
                    seen = 0
                    async for chunk in self._iter_frames(response):
                        seen += 1
                        yield replace(chunk, seq=seq)
                        seq += 1
                    if seen == 0:
                        # The server died without emitting audio or [DONE]:
                        # never resolve a turn as silence.
                        raise BackendError(
                            "pocket synthesis returned no audio",
                            code="internal",
                        )
            except BackendError:
                raise
            except httpx.HTTPError as exc:
                raise BackendError(f"pocket synthesis request failed: {exc}") from exc
        finally:
            if close:
                await client.aclose()

    async def _iter_frames(
        self, response: httpx.Response
    ) -> AsyncIterator[SynthesisChunk]:
        pending = b""
        last_rate = 24000
        async for raw in self._raw_chunks(response):
            pending += raw
            while b"\n\n" in pending:
                frame, pending = pending.split(b"\n\n", 1)
                chunk = self._parse_frame(frame)
                if chunk is not None:
                    if chunk.sample_rate:
                        last_rate = chunk.sample_rate
                    elif chunk.final:
                        chunk = SynthesisChunk(
                            data=chunk.data,
                            sample_rate=last_rate,
                            channels=chunk.channels,
                            sample_width=chunk.sample_width,
                            final=True,
                            seq=chunk.seq,
                        )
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
