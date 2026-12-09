"""Batch transcription on top of the vLLM realtime WebSocket.

vLLM's realtime endpoint is also the best way to transcribe complete files: we
stream the PCM16 audio through it in protocol-sized chunks, send a final
``input_audio_buffer.commit`` and wait for the ``transcription.done`` event.
This keeps one audio pipeline for both live and file-based requests.
"""

from __future__ import annotations

import asyncio
import json
import logging
from contextlib import suppress
from pathlib import Path
from typing import Any

from websockets.exceptions import ConnectionClosed

from .config import Settings
from .upstream import (
    append_pcm,
    finish_audio,
    open_upstream,
    start_transcription_session,
)

logger = logging.getLogger(__name__)


class BatchTranscriptionError(RuntimeError):
    """Raised when a batch transcription cannot be completed."""


class BatchTimeoutError(BatchTranscriptionError):
    """Raised when vLLM does not finish a batch transcription in time."""


def _max_audio_bytes(settings: Settings) -> int:
    if not settings.max_audio_seconds:
        return 0
    return int(settings.max_audio_seconds * settings.sample_rate * 2)


def _check_audio_size(settings: Settings, size: int) -> None:
    limit = _max_audio_bytes(settings)
    if limit and size > limit:
        raise BatchTranscriptionError(
            "Audio exceeds the maximum duration of "
            f"{settings.max_audio_seconds:g}s "
            f"({size / (settings.sample_rate * 2):.1f}s supplied)"
        )


async def _send_audio(
    settings: Settings,
    connection: Any,
    source: bytes | Path,
) -> None:
    if isinstance(source, (bytes, bytearray)):
        await append_pcm(
            connection, bytes(source), chunk_bytes=settings.audio_chunk_bytes
        )
    else:
        # Read larger blocks to keep syscall overhead low while still emitting
        # protocol-sized append events.
        read_size = max(settings.audio_chunk_bytes * 16, 64 * 1024)
        with source.open("rb") as handle:
            while True:
                chunk = await asyncio.to_thread(handle.read, read_size)
                if not chunk:
                    break
                await append_pcm(
                    connection, chunk, chunk_bytes=settings.audio_chunk_bytes
                )
    await finish_audio(connection)


async def transcribe_audio(
    settings: Settings,
    source: bytes | Path,
    *,
    model: str | None = None,
    language: str | None = None,
    prompt: str | None = None,
    api_key: str | None = None,
    timeout: float | None = None,
) -> dict[str, Any]:
    """Transcribe a PCM16LE mono file (or byte buffer) via the vLLM realtime API."""

    model = model or settings.current_model()
    timeout = timeout or settings.batch_timeout

    if isinstance(source, (bytes, bytearray)):
        size = len(source)
    else:
        if not source.exists():
            raise BatchTranscriptionError(f"Audio file not found: {source}")
        size = source.stat().st_size

    if size == 0:
        raise BatchTranscriptionError("Audio is empty")
    if size % 2:
        raise BatchTranscriptionError(
            "PCM audio must contain an even number of bytes (16-bit samples)"
        )
    _check_audio_size(settings, size)

    session: dict[str, Any] = {}
    done_payload: dict[str, Any] = {}
    errors: list[str] = []

    async with open_upstream(
        settings,
        model=model,
        api_key=api_key if api_key is not None else settings.vllm_api_key,
    ) as connection:
        session = await start_transcription_session(
            connection,
            model=model,
            language=language,
            prompt=prompt,
            timeout=settings.upstream_connect_timeout,
        )

        done = asyncio.Event()

        async def receive_events() -> None:
            try:
                async for raw in connection:
                    if isinstance(raw, bytes):
                        raw = raw.decode("utf-8", "replace")
                    try:
                        event = json.loads(raw)
                    except json.JSONDecodeError:
                        logger.debug("Ignoring non-JSON upstream event: %r", raw[:200])
                        continue
                    if not isinstance(event, dict):
                        continue

                    event_type = event.get("type")
                    if event_type == "transcription.done":
                        done_payload.update(event)
                        done.set()
                        return
                    if event_type == "error":
                        errors.append(str(event.get("error") or "Unknown upstream error"))
                        done.set()
                        return
            except ConnectionClosed as exc:
                errors.append(f"vLLM closed the connection: {exc}")
                done.set()
            except Exception as exc:  # pragma: no cover - defensive
                errors.append(str(exc))
                done.set()

        sender = asyncio.create_task(_send_audio(settings, connection, source))
        receiver = asyncio.create_task(receive_events())

        try:
            await asyncio.wait_for(done.wait(), timeout=timeout)
        except asyncio.TimeoutError as exc:
            raise BatchTimeoutError(
                f"Timed out after {timeout:g}s waiting for vLLM"
            ) from exc
        finally:
            for task in (sender, receiver):
                if not task.done():
                    task.cancel()
            results = await asyncio.gather(sender, receiver, return_exceptions=True)

    if errors:
        raise BatchTranscriptionError(errors[0])

    for result in results:
        if isinstance(result, BaseException) and not isinstance(
            result, asyncio.CancelledError
        ):
            raise BatchTranscriptionError(str(result))

    text = done_payload.get("text")
    if not isinstance(text, str):
        # Some servers only send deltas.  This fallback is intentionally
        # conservative; vLLM always includes ``text`` in transcription.done.
        text = ""

    return {
        "text": text.strip(),
        "model": model,
        "session_id": session.get("id"),
        "usage": done_payload.get("usage"),
    }


async def close_upstream_quietly(connection: Any) -> None:
    """Best-effort close used by callers that manage their own connections."""

    with suppress(Exception):
        await connection.close()
