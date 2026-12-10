"""Adapter for the stack's Voxtral realtime STT path.

Speaks the vLLM ``/v1/realtime`` WebSocket protocol (``session.update``,
``input_audio_buffer.append/commit``, ``transcription.delta`` /
``transcription.done``) — the same protocol the gateway's batch and
streaming endpoints use.  Standalone client (no ``app`` imports) so spike
harnesses can drive the incumbent engine through the adapter interface.
"""

from __future__ import annotations

import asyncio
import base64
import json
from collections.abc import Callable

from app.adapters.base import (
    BackendError,
    CapabilityRecord,
    TranscriptionDelta,
    TranscriptionResult,
    validate_extras,
)
from app.adapters.stt import SAMPLE_RATE, STTStreamSession


def _ws_url(base_url: str) -> str:
    base = base_url.rstrip("/")
    if base.startswith("http://"):
        return "ws://" + base[len("http://") :] + "/v1/realtime"
    if base.startswith("https://"):
        return "wss://" + base[len("https://") :] + "/v1/realtime"
    if base.startswith(("ws://", "wss://")):
        return base.rstrip("/") + "/v1/realtime"
    return "ws://" + base + "/v1/realtime"


class _VoxtralSession:
    """Live turn on the realtime endpoint."""

    def __init__(
        self,
        connection_cm,
        *,
        model: str,
        language: str | None,
        on_partial: Callable[[str], None] | None,
        on_delta: Callable[[TranscriptionDelta], None] | None = None,
        timeout: float,
    ) -> None:
        self._connection_cm = connection_cm
        self._connection = None
        self._model = model
        self._language = language
        self._on_partial = on_partial
        self._on_delta = on_delta
        self._timeout = timeout

    async def __aenter__(self) -> _VoxtralSession:
        self._connection = await self._connection_cm.__aenter__()
        event = await self._recv()
        if event.get("type") != "session.created":
            raise BackendError(f"unexpected handshake event: {str(event)[:200]!r}")
        update: dict = {"type": "session.update", "model": self._model}
        if self._language:
            # Forwarded for protocol compatibility; the engine ignores it
            # (verified byte-identical output across el/en/omitted).
            update["language"] = self._language
        await self._send(update)
        await self._send({"type": "input_audio_buffer.commit"})
        return self

    async def __aexit__(self, *exc: object) -> None:
        try:
            if self._connection is not None:
                await self._connection_cm.__aexit__(*exc)
        finally:
            self._connection = None

    async def _send(self, payload: dict) -> None:
        await self._connection.send(json.dumps(payload))

    async def _recv(self) -> dict:
        try:
            raw = await asyncio.wait_for(self._connection.recv(), self._timeout)
        except TimeoutError as exc:
            raise BackendError("timed out waiting for vLLM event") from exc
        except Exception as exc:
            raise BackendError(f"realtime connection failed: {exc}") from exc
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8", "replace")
        try:
            event = json.loads(raw)
        except ValueError as exc:
            raise BackendError(f"non-JSON upstream event: {raw[:200]!r}") from exc
        if not isinstance(event, dict):
            raise BackendError(f"unexpected upstream event: {raw[:200]!r}")
        return event

    async def append_audio(self, pcm16: bytes) -> None:
        for offset in range(0, len(pcm16), 4096):
            chunk = pcm16[offset : offset + 4096]
            try:
                await self._send(
                    {
                        "type": "input_audio_buffer.append",
                        "audio": base64.b64encode(chunk).decode("ascii"),
                    }
                )
            except Exception as exc:
                raise BackendError(f"failed to send audio: {exc}") from exc

    async def finalize(self) -> TranscriptionResult:
        await self._send({"type": "input_audio_buffer.commit", "final": True})
        text = ""
        while True:
            event = await self._recv()
            kind = event.get("type")
            if kind == "transcription.delta":
                delta = str(event.get("delta", ""))
                if delta:
                    if self._on_partial:
                        self._on_partial(delta)
                    if self._on_delta:
                        self._on_delta(
                            TranscriptionDelta(text=delta, language=self._language)
                        )
            elif kind == "transcription.done":
                text = str(event.get("text", ""))
                break
            elif kind == "error":
                raise BackendError(f"upstream error: {str(event.get('error'))[:300]!r}")
        # Language is honestly None: the engine ignores the language field,
        # so reporting the requested tag would pretend support (spike 002:
        # Greek fails silently with transliteration garbage, 101.78% WER).
        return TranscriptionResult(text=text, language=None)

    async def cancel(self, kind: str = "clear-input") -> None:
        # Best effort: tell the server to drop buffered input; the socket
        # stays usable. Model-side generation cannot be aborted here.
        try:
            if self._connection is not None:
                await self._send({"type": "input_audio_buffer.clear"})
        except Exception:
            pass


class VoxtralRealtimeSTT:
    """The incumbent STT engine, driven through its realtime socket."""

    name = "voxtral-realtime"
    supports_streaming = True
    supports_word_timestamps = False

    def __init__(self, base_url: str, model: str, *, timeout: float = 120.0) -> None:
        self._url = _ws_url(base_url)
        self._model = model
        self._timeout = timeout

    def _connect(self):
        from websockets.asyncio.client import connect

        return connect(self._url, max_size=16 * 1024 * 1024, open_timeout=self._timeout)

    async def transcribe(
        self,
        audio: bytes,
        *,
        sample_rate: int = SAMPLE_RATE,
        language: str | None = None,
        extras: dict | None = None,
    ) -> TranscriptionResult:
        validate_extras(self.capabilities().extras, extras, what="voxtral transcription")
        if sample_rate != SAMPLE_RATE:
            raise BackendError(f"expected {SAMPLE_RATE} Hz PCM16, got {sample_rate}")
        try:
            async with self.open_stream(language=language) as session:
                await session.append_audio(audio)
                return await session.finalize()
        except BackendError:
            raise
        except Exception as exc:
            raise BackendError(f"{type(exc).__name__}: {exc}") from exc

    def capabilities(self) -> CapabilityRecord:
        return CapabilityRecord(
            id=f"voxtral/{self._model}",
            tasks=("transcribe-batch", "transcribe-streaming"),
            input_streaming="segmented",
            output_streaming="generation-streaming",
            partials="native",
            turn_ownership="external",
            overlap=False,
            timestamps="none",
            concurrency="shared-server",
            transports=("websocket",),
            license="apache-2.0",
        )

    async def warm(self) -> None:
        return None

    def open_stream(
        self,
        *,
        language: str | None = None,
        on_partial: Callable[[str], None] | None = None,
        on_delta: Callable[[TranscriptionDelta], None] | None = None,
        extras: dict | None = None,
    ) -> STTStreamSession:
        validate_extras(self.capabilities().extras, extras, what="voxtral stream")
        return _VoxtralSession(  # type: ignore[return-value]
            self._connect(),
            model=self._model,
            language=language,
            on_partial=on_partial,
            on_delta=on_delta,
            timeout=self._timeout,
        )
