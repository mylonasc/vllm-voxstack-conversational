"""POST /v1/voices tests (gateway TestClient; runs in CI)."""

from __future__ import annotations

import struct
import wave
from io import BytesIO


def wav_bytes(seconds: float = 0.5, rate: int = 16000) -> bytes:
    frames = int(seconds * rate)
    pcm = struct.pack(f"<{frames}h", *(0 for _ in range(frames)))
    buffer = BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(pcm)
    return buffer.getvalue()


def test_upload_mints_stable_clone_id(make_client, tmp_path) -> None:
    client = make_client(voices_dir=str(tmp_path / "voices"))
    payload = wav_bytes()
    first = client.post(
        "/v1/voices", files={"audio": ("ref.wav", payload, "audio/wav")}
    )
    assert first.status_code == 200, first.text
    body = first.json()
    assert body["voice_id"].startswith("clone:")
    assert body["bytes"] == len(payload)
    second = client.post(
        "/v1/voices", files={"audio": ("ref.wav", payload, "audio/wav")}
    )
    assert second.json()["voice_id"] == body["voice_id"]
    stored = list((tmp_path / "voices").glob("*.wav"))
    assert len(stored) == 1


def test_upload_rejects_empty_and_garbage(make_client, tmp_path) -> None:
    client = make_client(voices_dir=str(tmp_path / "voices"))
    empty = client.post("/v1/voices", files={"audio": ("e.wav", b"", "audio/wav")})
    assert empty.status_code == 400
    garbage = client.post(
        "/v1/voices", files={"audio": ("e.wav", b"not audio" * 100, "audio/wav")}
    )
    assert garbage.status_code == 400


def test_upload_requires_service_key(make_client, tmp_path) -> None:
    client = make_client(service_api_key="secret", voices_dir=str(tmp_path / "v"))
    denied = client.post(
        "/v1/voices", files={"audio": ("ref.wav", wav_bytes(), "audio/wav")}
    )
    assert denied.status_code == 401
    allowed = client.post(
        "/v1/voices",
        files={"audio": ("ref.wav", wav_bytes(), "audio/wav")},
        headers={"Authorization": "Bearer secret"},
    )
    assert allowed.status_code == 200
