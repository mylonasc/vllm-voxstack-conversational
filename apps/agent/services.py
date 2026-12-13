"""Pipecat services backed by the local VoxStack gateway.

* :class:`VoxStackSTTService` — VAD-segmented STT. Each speech segment is
  posted to the gateway batch endpoint (``POST /v1/audio/transcriptions``)
  served by the Voxtral engine.
* :class:`VoxStackTTSService` — synthesis through the gateway TTS endpoint
  (``POST /v1/audio/speech``) served by the Qwen3-TTS engine.
* :class:`RawPcmSerializer` — minimal wire format for the vanilla-JS demo:
  binary 16-bit mono PCM frames in, binary PCM frames out.
"""

from __future__ import annotations

import io
import logging
import struct
import time
import wave
from collections.abc import AsyncGenerator
from contextlib import suppress

import httpx
from pipecat.frames.frames import (
    Frame,
    InputAudioRawFrame,
    OutputAudioRawFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
)
from pipecat.serializers.base_serializer import FrameSerializer
from pipecat.services.stt_service import SegmentedSTTService
from pipecat.services.tts_service import TTSService
from pipecat.utils.time import time_now_iso8601

from .capabilities import SpeechTarget
from .config import AgentSettings

logger = logging.getLogger(__name__)


def _describe_error(exc: BaseException) -> str:
    """One-line error description, including upstream status/body when present.

    Transport-only messages (``ConnectError ...``) hide *what* the upstream
    rejected; the status code and body snippet are what operators need to
    tell a dead engine from a bad request.
    """

    response = getattr(exc, "response", None)
    status = getattr(response, "status_code", None)
    if response is None or status is None:
        return f"{type(exc).__name__}: {exc}"
    with suppress(Exception):
        body = str(response.text)[:300]
        return f"HTTP {status}: {body!r} ({type(exc).__name__})"
    return f"HTTP {status}: <unreadable body> ({type(exc).__name__})"


def _stereo_to_mono(frames: bytes) -> bytes:
    """Average stereo PCM16 pairs down to mono (avoids the deprecated audioop)."""

    out = bytearray(len(frames) // 2)
    for i in range(0, len(frames) - 3, 4):
        left, right = struct.unpack_from("<hh", frames, i)
        struct.pack_into("<h", out, i // 2, (left + right) // 2)
    return bytes(out)


def decode_wav_pcm(data: bytes) -> tuple[bytes, int]:
    """Decode a WAV container to mono PCM16 bytes and its sample rate."""

    try:
        with wave.open(io.BytesIO(data), "rb") as handle:
            if handle.getsampwidth() != 2:
                raise ValueError(
                    f"expected 16-bit WAV, got {handle.getsampwidth() * 8}-bit"
                )
            channels = handle.getnchannels()
            rate = handle.getframerate()
            frames = handle.readframes(handle.getnframes())
    except (wave.Error, EOFError) as exc:
        raise ValueError(f"upstream did not return decodable WAV audio: {exc}") from exc
    if channels == 2:
        frames = _stereo_to_mono(frames)
    elif channels != 1:
        raise ValueError(f"unsupported WAV channel count: {channels}")
    return frames, rate


def _gateway_headers(settings: AgentSettings) -> dict[str, str]:
    return (
        {"Authorization": f"Bearer {settings.gateway_api_key}"}
        if settings.gateway_api_key
        else {}
    )


class VoxStackSTTService(SegmentedSTTService):
    """Transcribe VAD segments through the gateway batch endpoint."""

    def __init__(self, settings: AgentSettings, *, target: SpeechTarget | None = None, **kwargs) -> None:
        super().__init__(
            sample_rate=settings.sample_rate,
            trailing_silence_secs=settings.stt_trailing_silence,
            **kwargs,
        )
        self._agent_settings = settings
        self._target = target or SpeechTarget(None, settings.stt_model, settings.stt_language)
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(settings.stt_timeout)
        )

    async def cleanup(self) -> None:
        await self._client.aclose()
        await super().cleanup()

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame | None, None]:
        """Transcribe one WAV segment; ``audio`` arrives as a WAV container."""

        settings = self._agent_settings
        files = {"file": ("segment.wav", audio, "audio/wav")}
        data = {"response_format": "json"}
        if self._target.engine:
            data["engine"] = self._target.engine
        if self._target.model:
            data["model"] = self._target.model
        if self._target.language:
            data["language"] = self._target.language
        audio_seconds = len(audio) / 2 / 16000
        logger.debug(
            "STT request: model=%s language=%s audio=%.1fs",
            data.get("model") or "<engine default>",
            data.get("language") or "<auto>",
            audio_seconds,
        )
        started = time.perf_counter()
        try:
            response = await self._client.post(
                settings.stt_url,
                headers=_gateway_headers(settings),
                files=files,
                data=data,
            )
            response.raise_for_status()
            text = str(response.json().get("text", ""))
        except Exception as exc:
            logger.warning(
                "STT request failed (model=%s audio=%.1fs): %s",
                data.get("model") or "<engine default>",
                audio_seconds,
                _describe_error(exc),
            )
            yield None
            return
        logger.debug(
            "STT done: chars=%d in %.0fms",
            len(text),
            (time.perf_counter() - started) * 1000,
        )
        if text.strip():
            yield TranscriptionFrame(
                text=text.strip(),
                user_id="",
                timestamp=time_now_iso8601(),
            )
        else:
            yield None


class VoxStackTTSService(TTSService):
    """Synthesize speech through the gateway TTS endpoint."""

    def __init__(
        self, settings: AgentSettings, voice: str | None = None,
        *, target: SpeechTarget | None = None, **kwargs,
    ) -> None:
        super().__init__(sample_rate=settings.sample_rate, **kwargs)
        self._agent_settings = settings
        self._voice = voice if target is not None else voice or settings.tts_voice
        self._target = target or SpeechTarget(None, settings.tts_model, settings.tts_language)
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(settings.tts_timeout)
        )

    async def cleanup(self) -> None:
        await self._client.aclose()
        await super().cleanup()

    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame | None, None]:
        """Synthesize ``text``; yields one audio frame (base resamples it)."""

        settings = self._agent_settings
        body: dict[str, object] = {"input": text}
        if self._voice:
            body["voice"] = self._voice
        if self._target.engine:
            body["engine"] = self._target.engine
        if self._target.model:
            body["model"] = self._target.model
        if self._target.language:
            body["language"] = self._target.language
        logger.debug(
            "TTS request: model=%s voice=%s chars=%d",
            body.get("model") or "<engine default>",
            self._voice,
            len(text),
        )
        started = time.perf_counter()
        try:
            response = await self._client.post(
                settings.tts_url,
                headers=_gateway_headers(settings),
                json=body,
            )
            response.raise_for_status()
            pcm, rate = decode_wav_pcm(response.content)
        except Exception as exc:
            logger.warning(
                "TTS request failed (model=%s voice=%s chars=%d): %s",
                body.get("model") or "<engine default>",
                self._voice,
                len(text),
                _describe_error(exc),
            )
            yield None
            return
        logger.debug(
            "TTS done: audio=%.1fs @%dHz in %.0fms",
            len(pcm) / 2 / rate if rate else 0,
            rate,
            (time.perf_counter() - started) * 1000,
        )
        # The base class resamples to the service rate when it differs.
        yield TTSAudioRawFrame(
            audio=pcm, sample_rate=rate, num_channels=1, context_id=context_id
        )


class RawPcmSerializer(FrameSerializer):
    """Binary PCM16 mono frames in, binary PCM16 mono frames out.

    Control is deliberately absent: the browser demo streams microphone audio
    as binary messages and plays every binary message it receives.
    """

    def __init__(self, sample_rate: int = 16000, **kwargs) -> None:
        super().__init__(
            FrameSerializer.InputParams(
                audio_in_sample_rate=sample_rate,
                audio_out_sample_rate=sample_rate,
            ),
            **kwargs,
        )

    async def serialize(self, frame: Frame) -> str | bytes | None:
        if isinstance(frame, OutputAudioRawFrame):
            return bytes(frame.audio)
        return None

    async def deserialize(self, data: str | bytes) -> Frame | None:
        if not isinstance(data, (bytes, bytearray, memoryview)):
            return None
        audio = bytes(data)
        if len(audio) < 2:
            return None
        if len(audio) % 2:
            audio = audio[:-1]
        rate = self._params.audio_in_sample_rate or 16000
        return InputAudioRawFrame(audio=audio, sample_rate=rate, num_channels=1)
