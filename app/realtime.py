"""WebSocket handlers for realtime transcription.

Two endpoints are exposed:

``/v1/realtime``
    A transparent proxy to vLLM's OpenAI-Realtime-compatible WebSocket.  Use
    this when you already have a client that speaks the vLLM protocol.

``/v1/stream``
    A deliberately small protocol: send raw PCM16LE mono audio as binary
    frames, receive ``transcription.delta`` / ``transcription.done`` JSON
    events.  This is the easiest endpoint for browsers, mobile apps and
    embedded devices.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import json
import logging
from collections.abc import Awaitable, Callable

from fastapi import WebSocket, WebSocketDisconnect
from websockets.asyncio.client import ClientConnection
from websockets.exceptions import ConnectionClosed

from .auth import OPENAI_INSECURE_KEY_PREFIX, authenticate_websocket, parse_subprotocols
from .config import Settings
from .upstream import (
    UpstreamError,
    append_encoded_audio,
    append_pcm,
    finish_audio,
    open_upstream,
    start_transcription_session,
)

logger = logging.getLogger(__name__)


class SessionLimiter:
    """A small async semaphore with an active-session counter for health output."""

    def __init__(self, limit: int, acquire_timeout: float) -> None:
        self._semaphore = asyncio.Semaphore(limit)
        self._acquire_timeout = acquire_timeout
        self._active = 0

    @property
    def active(self) -> int:
        return self._active

    @property
    def limit(self) -> int:
        return self._semaphore._value + self._active  # type: ignore[attr-defined]

    async def acquire(self) -> bool:
        try:
            await asyncio.wait_for(self._semaphore.acquire(), timeout=self._acquire_timeout)
        except asyncio.TimeoutError:
            return False
        self._active += 1
        return True

    def release(self) -> None:
        self._active = max(0, self._active - 1)
        self._semaphore.release()


def _select_subprotocol(requested: list[str]) -> str | None:
    """Prefer a normal subprotocol over the key-carrying browser convention."""

    for protocol in requested:
        if not protocol.startswith(OPENAI_INSECURE_KEY_PREFIX):
            return protocol
    return requested[0] if requested else None


async def _safe_send_json(websocket: WebSocket, payload: dict) -> None:
    try:
        await websocket.send_json(payload)
    except Exception:
        logger.debug("Could not send WebSocket JSON", exc_info=True)


async def _safe_send_text(websocket: WebSocket, text: str) -> None:
    try:
        await websocket.send_text(text)
    except Exception:
        logger.debug("Could not send WebSocket text", exc_info=True)


async def _safe_close(websocket: WebSocket, code: int = 1000, reason: str = "") -> None:
    try:
        await websocket.close(code=code, reason=reason)
    except Exception:
        logger.debug("Could not close WebSocket", exc_info=True)


async def _run_bridge(
    client_to_upstream: Callable[[], Awaitable[None]],
    upstream_to_client: Callable[[], Awaitable[None]],
) -> None:
    """Run both directions until either side stops, then cancel the other."""

    tasks = [
        asyncio.create_task(client_to_upstream()),
        asyncio.create_task(upstream_to_client()),
    ]
    try:
        await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        results = await asyncio.gather(*tasks, return_exceptions=True)

    for result in results:
        if isinstance(result, BaseException) and not isinstance(
            result,
            (asyncio.CancelledError, WebSocketDisconnect, ConnectionClosed),
        ):
            logger.debug("WebSocket bridge task ended with an error", exc_info=result)


def _changes_bound_model(frame: str | bytes, model: str) -> bool:
    try:
        event = json.loads(frame)
    except (ValueError, UnicodeError):
        return False  # let the upstream handle malformed protocol frames
    if not isinstance(event, dict) or event.get("type") != "session.update":
        return False
    session = event.get("session")
    return ("model" in event and event["model"] != model) or (
        isinstance(session, dict) and "model" in session and session["model"] != model
    )


async def handle_realtime_passthrough(
    websocket: WebSocket,
    settings: Settings,
    limiter: SessionLimiter,
    *,
    bound_model: str | None = None,
) -> None:
    """Transparently proxy the OpenAI Realtime WebSocket protocol to vLLM."""

    authorised, upstream_api_key = authenticate_websocket(websocket, settings)
    requested = parse_subprotocols(websocket)
    await websocket.accept(subprotocol=_select_subprotocol(requested))

    if not authorised:
        await _safe_close(websocket, 1008, "Unauthorized")
        return

    if not await limiter.acquire():
        await _safe_close(websocket, 1013, "Too many active sessions")
        return

    model = bound_model or websocket.query_params.get("model") or settings.current_model()

    try:
        # Never forward the browser credential subprotocol to vLLM; it is a
        # service credential, not a protocol name.
        upstream_subprotocols = [
            protocol
            for protocol in requested
            if not protocol.startswith(OPENAI_INSECURE_KEY_PREFIX)
        ]

        async with open_upstream(
            settings,
            model=model,
            subprotocols=upstream_subprotocols,
            api_key=upstream_api_key,
        ) as upstream:

            async def client_to_upstream() -> None:
                while True:
                    message = await websocket.receive()
                    if message["type"] == "websocket.disconnect":
                        return
                    frame = message.get("text")
                    if frame is None:
                        frame = message.get("bytes")
                    if frame is not None:
                        if bound_model and _changes_bound_model(frame, bound_model):
                            await _safe_close(websocket, 1008, "Model does not match the selected engine")
                            return
                        await upstream.send(frame)

            async def upstream_to_client() -> None:
                try:
                    async for message in upstream:
                        if isinstance(message, bytes):
                            await websocket.send_bytes(message)
                        else:
                            await websocket.send_text(message)
                except ConnectionClosed:
                    await _safe_send_json(
                        websocket,
                        {"type": "error", "error": "vLLM closed the connection"},
                    )

            await _run_bridge(client_to_upstream, upstream_to_client)
    except UpstreamError as exc:
        logger.warning("Realtime upstream unavailable: %s", exc)
        await _safe_send_json(websocket, {"type": "error", "error": str(exc)})
        await _safe_close(websocket, 1011, "Upstream unavailable")
    except Exception:
        logger.exception("Unhandled realtime proxy failure")
        await _safe_close(websocket, 1011, "Internal error")
    finally:
        limiter.release()
        await _safe_close(websocket)


async def _wait_for_done(
    upstream: ClientConnection,
    done_event: asyncio.Event,
    *,
    send_final: bool = True,
) -> None:
    if send_final:
        try:
            await finish_audio(upstream)
        except Exception:
            return
    try:
        await asyncio.wait_for(done_event.wait(), timeout=30.0)
    except asyncio.TimeoutError:
        logger.debug("Timed out waiting for the final transcription event")


async def _bridge_simple(
    websocket: WebSocket,
    upstream: ClientConnection,
    settings: Settings,
) -> None:
    done_event = asyncio.Event()
    audio_bytes_sent = 0
    max_audio_bytes = (
        int(settings.max_audio_seconds * settings.sample_rate * 2)
        if settings.max_audio_seconds
        else 0
    )
    limit_reported = False
    final_sent = False

    async def client_to_upstream() -> None:
        nonlocal audio_bytes_sent, limit_reported, final_sent

        while True:
            try:
                message = await asyncio.wait_for(
                    websocket.receive(),
                    timeout=settings.session_idle_timeout or None,
                )
            except asyncio.TimeoutError:
                await _safe_send_json(
                    websocket,
                    {"type": "error", "error": "Session idle timeout"},
                )
                await _wait_for_done(
                    upstream, done_event, send_final=not final_sent
                )
                return

            if message["type"] == "websocket.disconnect":
                return

            data = message.get("bytes")
            if data is not None:
                audio_bytes_sent += len(data)
                if max_audio_bytes and audio_bytes_sent > max_audio_bytes and not limit_reported:
                    limit_reported = True
                    await _safe_send_json(
                        websocket,
                        {
                            "type": "error",
                            "error": (
                                "Maximum audio duration reached "
                                f"({settings.max_audio_seconds:g}s); finishing the session"
                            ),
                        },
                    )
                    await _wait_for_done(
                        upstream, done_event, send_final=not final_sent
                    )
                    return
                if not limit_reported:
                    await append_pcm(upstream, data, chunk_bytes=settings.audio_chunk_bytes)
                continue

            text = message.get("text")
            if text is None:
                continue

            try:
                event = json.loads(text)
            except json.JSONDecodeError:
                await _safe_send_json(
                    websocket,
                    {"type": "error", "error": "Control messages must be JSON"},
                )
                continue

            if not isinstance(event, dict):
                await _safe_send_json(
                    websocket,
                    {"type": "error", "error": "Control messages must be JSON objects"},
                )
                continue

            event_type = event.get("type")

            if event_type == "input_audio_buffer.append":
                audio = event.get("audio")
                if not isinstance(audio, str):
                    await _safe_send_json(
                        websocket,
                        {"type": "error", "error": "input_audio_buffer.append requires base64 'audio'"},
                    )
                    continue
                try:
                    decoded = base64.b64decode(audio, validate=True)
                except (binascii.Error, ValueError):
                    await _safe_send_json(
                        websocket,
                        {"type": "error", "error": "audio is not valid base64"},
                    )
                    continue
                audio_bytes_sent += len(decoded)
                if max_audio_bytes and audio_bytes_sent > max_audio_bytes and not limit_reported:
                    limit_reported = True
                    await _safe_send_json(
                        websocket,
                        {
                            "type": "error",
                            "error": (
                                "Maximum audio duration reached "
                                f"({settings.max_audio_seconds:g}s); finishing the session"
                            ),
                        },
                    )
                    await _wait_for_done(
                        upstream, done_event, send_final=not final_sent
                    )
                    return
                if not limit_reported:
                    await append_encoded_audio(upstream, audio)
                continue

            if event_type == "input_audio_buffer.commit":
                is_final = bool(event.get("final", False))
                await upstream.send(
                    json.dumps(
                        {
                            "type": "input_audio_buffer.commit",
                            "final": is_final,
                        }
                    )
                )
                if is_final:
                    final_sent = True
                continue

            if event_type == "ping":
                await _safe_send_json(websocket, {"type": "pong"})
                continue

            if event_type == "close":
                await _wait_for_done(
                    upstream, done_event, send_final=not final_sent
                )
                return

            await _safe_send_json(
                websocket,
                {"type": "error", "error": f"Unsupported event type: {event_type!r}"},
            )

    async def upstream_to_client() -> None:
        try:
            async for message in upstream:
                if isinstance(message, bytes):
                    continue
                try:
                    event = json.loads(message)
                except json.JSONDecodeError:
                    await _safe_send_text(websocket, message)
                    continue
                if not isinstance(event, dict):
                    continue
                event_type = event.get("type")
                if event_type == "session.created":
                    continue
                await _safe_send_json(websocket, event)
                if event_type in {"transcription.done", "error"}:
                    # Both events end the usefulness of the session: waiters are
                    # released and the bridge stops, which lets the handler
                    # close the client socket after the terminal event is sent.
                    done_event.set()
                    return
        except ConnectionClosed:
            await _safe_send_json(
                websocket,
                {"type": "error", "error": "vLLM closed the connection"},
            )
            done_event.set()

    await _run_bridge(client_to_upstream, upstream_to_client)


async def handle_simple_stream(
    websocket: WebSocket,
    settings: Settings,
    limiter: SessionLimiter,
) -> None:
    """Raw PCM in, JSON transcription events out."""

    authorised, upstream_api_key = authenticate_websocket(websocket, settings)
    requested = parse_subprotocols(websocket)
    await websocket.accept(subprotocol=_select_subprotocol(requested))

    if not authorised:
        await _safe_close(websocket, 1008, "Unauthorized")
        return

    if not await limiter.acquire():
        await _safe_close(websocket, 1013, "Too many active sessions")
        return

    model = websocket.query_params.get("model") or settings.current_model()
    language = websocket.query_params.get("language") or None
    prompt = websocket.query_params.get("prompt") or None

    try:
        async with open_upstream(
            settings,
            model=model,
            api_key=upstream_api_key,
        ) as upstream:
            session = await start_transcription_session(
                upstream,
                model=model,
                language=language,
                prompt=prompt,
                timeout=settings.upstream_connect_timeout,
            )
            await _safe_send_json(
                websocket,
                {
                    "type": "session.created",
                    "id": session.get("id"),
                    "model": model,
                    "language": language,
                    "encoding": "pcm_s16le",
                    "sample_rate": settings.sample_rate,
                    "channels": 1,
                    "max_audio_seconds": settings.max_audio_seconds or None,
                },
            )
            await _bridge_simple(websocket, upstream, settings)
    except UpstreamError as exc:
        logger.warning("Simple stream upstream unavailable: %s", exc)
        await _safe_send_json(websocket, {"type": "error", "error": str(exc)})
        await _safe_close(websocket, 1011, "Upstream unavailable")
    except Exception:
        logger.exception("Unhandled simple-stream failure")
        await _safe_close(websocket, 1011, "Internal error")
    finally:
        limiter.release()
        await _safe_close(websocket)
