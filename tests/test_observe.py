"""Tests for the agent session observer (frame -> UI event translation)."""

from __future__ import annotations

import asyncio
import time

import pytest

pipecat = pytest.importorskip("pipecat")


def test_describe_turn_boundaries() -> None:
    from pipecat.frames.frames import (
        UserStartedSpeakingFrame,
        UserStoppedSpeakingFrame,
    )

    from apps.agent.observe import describe

    assert describe(UserStartedSpeakingFrame()) == {"type": "user_started"}
    assert describe(UserStoppedSpeakingFrame()) == {"type": "user_stopped"}


def test_describe_transcripts() -> None:
    from pipecat.frames.frames import InterimTranscriptionFrame, TranscriptionFrame

    from apps.agent.observe import describe

    assert describe(InterimTranscriptionFrame(text="hel", user_id="", timestamp="t")) == {
        "type": "partial",
        "text": "hel",
    }
    assert describe(InterimTranscriptionFrame(text="  ", user_id="", timestamp="t")) is None
    assert describe(TranscriptionFrame(text=" hello ", user_id="", timestamp="t")) == {
        "type": "transcript",
        "text": "hello",
    }
    assert describe(TranscriptionFrame(text="", user_id="", timestamp="t")) is None


def test_describe_llm_stream() -> None:
    from pipecat.frames.frames import (
        LLMFullResponseEndFrame,
        LLMFullResponseStartFrame,
        LLMTextFrame,
    )

    from apps.agent.observe import describe

    assert describe(LLMFullResponseStartFrame()) == {"type": "llm_start"}
    assert describe(LLMTextFrame(text="Hi")) == {"type": "token", "text": "Hi"}
    assert describe(LLMTextFrame(text="")) is None
    assert describe(LLMFullResponseEndFrame()) == {"type": "llm_end"}


def test_describe_bot_audio_and_errors() -> None:
    from pipecat.frames.frames import (
        BotStartedSpeakingFrame,
        BotStoppedSpeakingFrame,
        ErrorFrame,
        OutputAudioRawFrame,
        TTSAudioRawFrame,
    )

    from apps.agent.observe import describe

    assert describe(BotStartedSpeakingFrame()) == {"type": "bot_started"}
    assert describe(BotStoppedSpeakingFrame()) == {"type": "bot_stopped"}
    assert describe(
        TTSAudioRawFrame(audio=b"\x00" * 320, sample_rate=16000, num_channels=1)
    ) == {"type": "audio", "bytes": 320}
    assert describe(OutputAudioRawFrame(audio=b"\x00" * 10, sample_rate=16000, num_channels=1)) is None
    assert "error" in (describe(ErrorFrame(error="boom")) or {}).get("type", "")


def test_session_events_register_emit_unregister() -> None:
    from apps.agent.observe import SessionEvents

    async def run() -> None:
        queue = SessionEvents.register("s1")
        # A second subscriber (e.g. /ws after /events) shares the queue.
        assert SessionEvents.register("s1") is queue
        SessionEvents.emit("s1", {"type": "token", "text": "Hi"})
        SessionEvents.emit("s1", {"type": "token", "text": " there"})
        first = await queue.get()
        second = await queue.get()
        assert (first["seq"], first["type"], first["text"]) == (1, "token", "Hi")
        assert (second["seq"], second["type"], second["text"]) == (2, "token", " there")
        assert "t" in first
        SessionEvents.unregister("s1")
        # Emitting after unregister is a silent no-op.
        SessionEvents.emit("s1", {"type": "token", "text": "lost"})

    asyncio.run(run())


def test_observer_forwards_and_throttles_audio() -> None:
    from pipecat.frames.frames import TranscriptionFrame, TTSAudioRawFrame
    from pipecat.observers.base_observer import FramePushed

    from apps.agent.observe import SessionEvents, SessionObserver

    async def run() -> None:
        queue = SessionEvents.register("s2")
        observer = SessionObserver("s2")

        async def push(frame) -> None:
            await observer.on_push_frame(
                FramePushed(
                    source=None,
                    destination=None,
                    frame=frame,
                    direction=None,
                    timestamp=time.time(),
                )
            )

        await push(TranscriptionFrame(text="hi", user_id="", timestamp="t"))
        await push(
            TTSAudioRawFrame(audio=b"\x00" * 100, sample_rate=16000, num_channels=1)
        )
        # Second audio frame within a second is throttled away.
        await push(
            TTSAudioRawFrame(audio=b"\x00" * 100, sample_rate=16000, num_channels=1)
        )
        got = [await queue.get(), await queue.get()]
        assert [event["type"] for event in got] == ["transcript", "audio"]
        assert queue.empty()
        SessionEvents.unregister("s2")

    asyncio.run(run())
