"""Thin async client for vLLM's Realtime transcription WebSocket API."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from websockets.asyncio.client import ClientConnection, connect
from websockets.exceptions import ConnectionClosed

from .config import Settings

logger = logging.getLogger(__name__)


class UpstreamError(RuntimeError):
    """Raised when the vLLM upstream cannot be reached or returns an error."""


def _auth_headers(api_key: str | None) -> dict[str, str]:
    return {"Authorization": f"Bearer {api_key}"} if api_key else {}


@asynccontextmanager
async def open_upstream(
    settings: Settings,
    *,
    model: str,
    subprotocols: list[str] | None = None,
    api_key: str | None = None,
) -> AsyncIterator[ClientConnection]:
    """Open a WebSocket connection to vLLM's ``/v1/realtime`` endpoint."""

    url = settings.upstream_ws_url(model)
    try:
        connection = await connect(
            url,
            additional_headers=_auth_headers(api_key or settings.vllm_api_key),
            subprotocols=subprotocols or None,
            open_timeout=settings.upstream_connect_timeout,
            ping_interval=settings.upstream_ping_interval or None,
            ping_timeout=settings.upstream_ping_timeout or None,
            max_size=settings.upstream_max_message_bytes,
            close_timeout=5,
        )
    except Exception as exc:  # websockets raises several handshake/OS exceptions
        raise UpstreamError(f"Could not connect to vLLM at {url}: {exc}") from exc

    try:
        yield connection
    finally:
        try:
            await connection.close()
        except Exception:  # pragma: no cover - best effort cleanup
            logger.debug("Error while closing upstream WebSocket", exc_info=True)


async def recv_json(
    connection: ClientConnection,
    *,
    timeout: float | None = None,
) -> dict[str, Any]:
    """Receive one JSON object from the upstream connection."""

    try:
        if timeout:
            message = await asyncio.wait_for(connection.recv(), timeout=timeout)
        else:
            message = await connection.recv()
    except asyncio.TimeoutError as exc:
        raise UpstreamError("Timed out waiting for vLLM") from exc
    except ConnectionClosed as exc:
        raise UpstreamError(f"vLLM closed the connection: {exc}") from exc

    if isinstance(message, bytes):
        message = message.decode("utf-8", "replace")

    try:
        event = json.loads(message)
    except json.JSONDecodeError as exc:
        raise UpstreamError(f"vLLM returned a non-JSON event: {message[:200]!r}") from exc

    if not isinstance(event, dict):
        raise UpstreamError(f"vLLM returned an unexpected event: {event!r}")
    return event


async def start_transcription_session(
    connection: ClientConnection,
    *,
    model: str,
    language: str | None = None,
    prompt: str | None = None,
    timeout: float = 30.0,
) -> dict[str, Any]:
    """Perform the vLLM realtime handshake and prepare for audio.

    vLLM sends ``session.created`` immediately, then expects a
    ``session.update`` containing the model and a non-final
    ``input_audio_buffer.commit`` before audio is appended.

    ``language`` and ``prompt`` are only sent when supplied.  Recent vLLM
    releases accept them, but older builds only understand ``model``; keeping
    the fields optional preserves compatibility with both.
    """

    event = await recv_json(connection, timeout=timeout)
    if event.get("type") != "session.created":
        raise UpstreamError(f"Unexpected vLLM handshake event: {event!r}")

    update: dict[str, Any] = {"type": "session.update", "model": model}
    if language:
        update["language"] = language
    if prompt:
        update["prompt"] = prompt

    await connection.send(json.dumps(update))
    await connection.send(json.dumps({"type": "input_audio_buffer.commit"}))
    return event


def encode_pcm(chunk: bytes) -> str:
    return base64.b64encode(chunk).decode("ascii")


async def append_pcm(
    connection: ClientConnection,
    pcm: bytes,
    *,
    chunk_bytes: int = 4096,
) -> None:
    """Base64-encode and append PCM16 audio in protocol-sized chunks."""

    for offset in range(0, len(pcm), chunk_bytes):
        chunk = pcm[offset : offset + chunk_bytes]
        await connection.send(
            json.dumps({"type": "input_audio_buffer.append", "audio": encode_pcm(chunk)})
        )


async def append_encoded_audio(connection: ClientConnection, audio: str) -> None:
    await connection.send(json.dumps({"type": "input_audio_buffer.append", "audio": audio}))


async def finish_audio(connection: ClientConnection) -> None:
    await connection.send(json.dumps({"type": "input_audio_buffer.commit", "final": True}))
