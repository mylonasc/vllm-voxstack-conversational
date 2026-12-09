"""Live session observability for the voice agent.

A :class:`SessionObserver` watches every frame pushed through a voice
pipeline (``observe_every_push=False`` so each frame is reported once) and
translates the interesting ones into small JSON events:

* ``user_started`` / ``user_stopped`` — VAD turn boundaries
* ``partial`` — interim transcript while the user speaks
* ``transcript`` — final user utterance
* ``llm_start`` — the LLM turn begins
* ``token`` — one streamed LLM text delta
* ``llm_end`` — the LLM turn finished
* ``bot_started`` / ``bot_stopped`` — bot audio starts/stops playing
* ``audio`` — throttled TTS byte counter (at most one per second)
* ``error`` — pipeline error text

Events are fanned out per session through :class:`SessionEvents` queues. The
FastAPI app exposes them as server-sent events on ``GET /events`` so the demo
page can render turns, live tokens and a pipeline state diagram without
touching the audio socket.
"""

from __future__ import annotations

import asyncio
import logging
import time
from contextlib import suppress
from typing import Any

from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    ErrorFrame,
    Frame,
    InterimTranscriptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.observers.base_observer import BaseObserver, FramePushed

logger = logging.getLogger(__name__)


class SessionEvents:
    """Per-session event queues shared between pipelines and SSE clients."""

    _queues: dict[str, asyncio.Queue[dict[str, Any]]] = {}
    _seq: dict[str, int] = {}

    @classmethod
    def register(cls, session_id: str, maxsize: int = 500) -> asyncio.Queue[dict[str, Any]]:
        # The SSE stream usually subscribes before /ws starts the pipeline;
        # both must share one queue, so never replace an existing one. The
        # voice session unregisters it when the socket closes.
        existing = cls._queues.get(session_id)
        if existing is not None:
            return existing
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=maxsize)
        cls._queues[session_id] = queue
        cls._seq[session_id] = 0
        return queue

    @classmethod
    def unregister(cls, session_id: str) -> None:
        cls._queues.pop(session_id, None)
        cls._seq.pop(session_id, None)

    @classmethod
    def emit(cls, session_id: str, event: dict[str, Any]) -> None:
        queue = cls._queues.get(session_id)
        if queue is None:
            return
        cls._seq[session_id] = cls._seq.get(session_id, 0) + 1
        payload = {
            "seq": cls._seq[session_id],
            "t": round(time.time(), 3),
            **event,
        }
        if queue.full():
            with suppress(asyncio.QueueEmpty):
                queue.get_nowait()
        with suppress(asyncio.QueueFull):
            queue.put_nowait(payload)


def describe(frame: Frame) -> dict[str, Any] | None:
    """Translate one pipeline frame into a UI event (None = not interesting)."""

    if isinstance(frame, UserStartedSpeakingFrame):
        return {"type": "user_started"}
    if isinstance(frame, UserStoppedSpeakingFrame):
        return {"type": "user_stopped"}
    if isinstance(frame, InterimTranscriptionFrame):
        text = (frame.text or "").strip()
        return {"type": "partial", "text": text} if text else None
    if isinstance(frame, TranscriptionFrame):
        text = (frame.text or "").strip()
        return {"type": "transcript", "text": text} if text else None
    if isinstance(frame, LLMFullResponseStartFrame):
        return {"type": "llm_start"}
    if isinstance(frame, LLMTextFrame):
        return {"type": "token", "text": frame.text or ""} if frame.text else None
    if isinstance(frame, LLMFullResponseEndFrame):
        return {"type": "llm_end"}
    if isinstance(frame, BotStartedSpeakingFrame):
        return {"type": "bot_started"}
    if isinstance(frame, BotStoppedSpeakingFrame):
        return {"type": "bot_stopped"}
    if isinstance(frame, TTSAudioRawFrame):
        return {"type": "audio", "bytes": len(frame.audio or b"")}
    if isinstance(frame, ErrorFrame):
        return {"type": "error", "message": str(getattr(frame, "error", frame))[:500]}
    return None


class SessionObserver(BaseObserver):
    """Report each pushed frame once into the session's event queue."""

    def __init__(self, session_id: str, **kwargs: Any) -> None:
        super().__init__(observe_every_push=False, **kwargs)
        self._session_id = session_id
        self._last_audio_emit = 0.0

    async def on_push_frame(self, data: FramePushed) -> None:
        try:
            event = describe(data.frame)
        except Exception:
            logger.debug("Could not describe frame %r", data.frame, exc_info=True)
            return
        if event is None:
            return
        if event["type"] == "audio":
            now = time.monotonic()
            if now - self._last_audio_emit < 1.0:
                return
            self._last_audio_emit = now
        SessionEvents.emit(self._session_id, event)
