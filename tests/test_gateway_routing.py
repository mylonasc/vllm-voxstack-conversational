"""Gateway capability routing tests (TestClient; runs in CI)."""

from __future__ import annotations

QWEN = "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice"
NEMOTRON = "nvidia/nemotron-speech-streaming-en-0.6b"


def test_models_serve_capability_records(make_client) -> None:
    client = make_client(served_model=QWEN)
    body = client.get("/v1/models").json()
    assert body["object"] == "list"
    assert len(body["data"]) == 1  # STT and TTS serve the same id here
    caps = body["data"][0].get("capabilities")
    assert caps is not None
    assert caps["version"] == "0.2"
    assert "transcribe-batch" in caps["tasks"] or "synthesize" in caps["tasks"]
    assert isinstance(caps.get("voices"), list)


def test_ready_reports_warmed_engines(make_client) -> None:
    client = make_client(served_model=QWEN)
    body = client.get("/ready").json()
    # Upstream is a fake websocket server here, so status is unavailable —
    # but warm-gating fields must still be reported (EIFN-08).
    assert body["warmed"] is True
    assert body["tts"] == "qwen3-tts/" + QWEN


def test_unknown_voice_rejected_before_engine(make_client) -> None:
    client = make_client(served_model=QWEN)
    response = client.post(
        "/v1/audio/speech", json={"input": "hi", "voice": "Chelsie"}
    )
    assert response.status_code == 400
    body = response.json()
    assert body["code"] == "invalid_voice"
    assert body["retryable"] is False


def test_unsupported_language_rejected_before_engine(make_client) -> None:
    client = make_client(served_model=NEMOTRON)
    response = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("clip.pcm", b"\x00\x01" * 8000, "audio/x-pcm")},
        data={"model": NEMOTRON, "language": "el"},
    )
    assert response.status_code == 400
    assert response.json()["code"] == "unsupported_language"


def test_models_require_service_key(make_client) -> None:
    client = make_client(service_api_key="secret", served_model=QWEN)
    assert client.get("/v1/models").status_code == 401
    # Readiness stays public; upstream is a fake WS server here, so the
    # probe fails — but warm-gating fields must still be reported.
    assert client.get("/ready").json()["warmed"] is True
