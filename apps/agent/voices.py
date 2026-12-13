"""Server-side voice registry for the agent: fixed catalog + clone uploads.

The UI dropdown lists ``settings.tts_voice_list``. When the engine supports
voice cloning (``settings.voice_cloning``), the UI can also record a sample;
uploaded WAVs are kept here in memory under ``clone:<id>`` and become
selectable voices. The id is passed through to the TTS engine as the voice
name, so cloning only produces audio on engines that understand it — a fixed
catalog model answers with a clear error instead (see the gateway logs).
"""

from __future__ import annotations

import io
import threading
import wave


class VoiceValidationError(ValueError):
    """Raised when an uploaded clone sample is not usable audio."""


MAX_CLONE_BYTES = 5 * 1024 * 1024
MAX_CLONE_SECONDS = 60.0


def inspect_clone_wav(payload: bytes) -> dict[str, float | int | str]:
    """Validate an uploaded WAV and describe it.

    Returns ``{"seconds": ..., "sample_rate": ..., "channels": ...}``.
    """

    if not payload:
        raise VoiceValidationError("empty upload")
    if len(payload) > MAX_CLONE_BYTES:
        raise VoiceValidationError(
            f"sample is {len(payload) / 1048576:.1f} MB, limit is "
            f"{MAX_CLONE_BYTES / 1048576:.0f} MB"
        )
    try:
        with wave.open(io.BytesIO(payload), "rb") as handle:
            if handle.getsampwidth() != 2:
                raise VoiceValidationError("sample must be 16-bit PCM WAV")
            channels = handle.getnchannels()
            rate = handle.getframerate()
            frames = handle.readframes(handle.getnframes())
    except (wave.Error, EOFError) as exc:
        raise VoiceValidationError(f"not a decodable WAV file: {exc}") from exc
    seconds = len(frames) / max(1, channels) / 2 / rate if rate else 0
    if seconds < 1.0:
        raise VoiceValidationError("sample is too short (need >= 1 s of audio)")
    if seconds > MAX_CLONE_SECONDS:
        raise VoiceValidationError(
            f"sample is {seconds:.0f}s, limit is {MAX_CLONE_SECONDS:.0f}s"
        )
    return {"seconds": round(seconds, 1), "sample_rate": rate, "channels": channels}


class VoiceStore:
    """Thread-safe in-memory store for uploaded clone samples."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._items: dict[str, dict] = {}
        self._counter = 0

    def add(self, name: str, payload: bytes) -> dict:
        """Store a validated WAV, returning its ``clone:<id>`` descriptor."""

        meta = inspect_clone_wav(payload)
        with self._lock:
            self._counter += 1
            voice_id = f"c{self._counter}"
            self._items[voice_id] = {
                "id": voice_id,
                "name": name.strip() or f"clone {self._counter}",
                "audio": bytes(payload),
                "seconds": meta["seconds"],
                "sample_rate": meta["sample_rate"],
            }
            item = self._items[voice_id]
        return {
            "voice": f"clone:{voice_id}",
            "id": item["id"],
            "name": item["name"],
            "seconds": item["seconds"],
        }

    def get(self, voice_id: str) -> dict | None:
        with self._lock:
            item = self._items.get(voice_id)
            return dict(item) if item else None

    def list(self) -> list[dict]:
        with self._lock:
            return [
                {
                    "voice": f"clone:{item['id']}",
                    "name": item["name"],
                    "seconds": item["seconds"],
                }
                for item in self._items.values()
            ]

    @staticmethod
    def split_clone_id(voice: str) -> str | None:
        """Return the clone id for ``clone:<id>`` voices, else None."""

        text = (voice or "").strip()
        if text.startswith("clone:") and len(text) > len("clone:"):
            return text[len("clone:") :]
        return None
