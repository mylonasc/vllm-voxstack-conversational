from __future__ import annotations

import base64
import io
import shutil
import wave

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from app.main import create_app


def drain_until_done(websocket, limit: int = 20) -> list[dict]:
    events: list[dict] = []
    for _ in range(limit):
        event = websocket.receive_json()
        events.append(event)
        if event.get("type") in {"transcription.done", "error"}:
            return events
    raise AssertionError(f"Did not receive transcription.done: {events!r}")


# ---------------------------------------------------------------------------
# Health / metadata
# ---------------------------------------------------------------------------
def test_health_is_public(make_client) -> None:
    client = make_client()
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model"] == "test-model"
    assert body["tts_model"] == "test-model"
    assert body["max_sessions"] == 4


def test_root_lists_endpoints(make_client) -> None:
    client = make_client()
    body = client.get("/").json()
    assert body["health"] == "/health"
    assert body["docs"] == "/docs"


def test_models_requires_service_key(make_client) -> None:
    client = make_client(service_api_key="secret")

    assert client.get("/v1/models").status_code == 401

    bearer = client.get(
        "/v1/models", headers={"Authorization": "Bearer secret"}
    )
    assert bearer.status_code == 200
    assert bearer.json()["data"][0]["id"] == "test-model"

    header = client.get("/v1/models", headers={"X-API-Key": "secret"})
    assert header.status_code == 200

    wrong = client.get(
        "/v1/models", headers={"Authorization": "Bearer nope"}
    )
    assert wrong.status_code == 401


# ---------------------------------------------------------------------------
# Simplified stream
# ---------------------------------------------------------------------------
def test_stream_binary_pcm(make_client, fake_vllm) -> None:
    client = make_client()
    pcm = b"\x00\x00" * 1600  # 0.1s @ 16kHz

    with client.websocket_connect("/v1/stream?model=test-model") as websocket:
        created = websocket.receive_json()
        assert created["type"] == "session.created"
        assert created["encoding"] == "pcm_s16le"
        assert created["sample_rate"] == 16000

        websocket.send_bytes(pcm)
        websocket.send_json({"type": "input_audio_buffer.commit", "final": True})

        events = drain_until_done(websocket)
        with pytest.raises(WebSocketDisconnect) as excinfo:
            websocket.receive_json()

    assert excinfo.value.code == 1000
    assert events[-1]["type"] == "transcription.done"
    assert events[-1]["text"] == "hello world"
    deltas = [event["delta"] for event in events if event["type"] == "transcription.delta"]
    assert deltas == ["hello", " world"]

    append_events = [
        event
        for event in fake_vllm.received
        if event.get("type") == "input_audio_buffer.append"
    ]
    assert append_events
    assert b"".join(base64.b64decode(e["audio"]) for e in append_events) == pcm


def test_stream_base64_append_and_close(make_client) -> None:
    client = make_client()
    pcm = b"\x01\x00" * 320

    with client.websocket_connect("/v1/stream") as websocket:
        websocket.receive_json()
        websocket.send_json(
            {
                "type": "input_audio_buffer.append",
                "audio": base64.b64encode(pcm).decode("ascii"),
            }
        )
        websocket.send_json({"type": "close"})
        events = drain_until_done(websocket)
        with pytest.raises(WebSocketDisconnect) as excinfo:
            websocket.receive_json()

    assert excinfo.value.code == 1000
    assert events[-1]["type"] == "transcription.done"
    assert events[-1]["text"] == "hello world"


def test_stream_rejects_bad_control_messages(make_client) -> None:
    client = make_client()
    with client.websocket_connect("/v1/stream") as websocket:
        websocket.receive_json()
        websocket.send_text("not json")
        error = websocket.receive_json()
        assert error["type"] == "error"
        assert "JSON" in error["error"]

        websocket.send_json({"type": "input_audio_buffer.append", "audio": "!!!"})
        error = websocket.receive_json()
        assert error["type"] == "error"
        assert "base64" in error["error"]


# ---------------------------------------------------------------------------
# Realtime passthrough
# ---------------------------------------------------------------------------
def test_realtime_passthrough(make_client, fake_vllm) -> None:
    client = make_client()
    pcm = b"\x00\x00" * 320

    with client.websocket_connect(
        "/v1/realtime?model=test-model",
        subprotocols=["realtime"],
    ) as websocket:
        created = websocket.receive_json()
        assert created["type"] == "session.created"
        assert websocket.accepted_subprotocol == "realtime"

        websocket.send_json({"type": "session.update", "model": "test-model"})
        websocket.send_json({"type": "input_audio_buffer.commit"})
        websocket.send_json(
            {
                "type": "input_audio_buffer.append",
                "audio": base64.b64encode(pcm).decode("ascii"),
            }
        )
        websocket.send_json({"type": "input_audio_buffer.commit", "final": True})

        events = drain_until_done(websocket)

    assert events[-1]["text"] == "hello world"
    assert any(
        event.get("type") == "session.update"
        and event.get("model") == "test-model"
        for event in fake_vllm.received
    )


# ---------------------------------------------------------------------------
# Batch transcription
# ---------------------------------------------------------------------------
def test_batch_raw_pcm(make_client) -> None:
    client = make_client()
    pcm = b"\x00\x00" * 1600

    response = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("audio.pcm", pcm, "audio/pcm")},
        data={"model": "test-model", "response_format": "json"},
    )

    assert response.status_code == 200
    assert response.json() == {"text": "hello world"}


def test_batch_text_response_format(make_client) -> None:
    client = make_client()
    response = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("audio.raw", b"\x00\x00" * 100, "application/octet-stream")},
        data={"response_format": "text"},
    )
    assert response.status_code == 200
    assert response.text == "hello world"


def test_batch_verbose_json(make_client) -> None:
    client = make_client()
    response = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("audio.pcm", b"\x00\x00" * 16000, "audio/pcm")},
        data={"response_format": "verbose_json", "language": "en"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["text"] == "hello world"
    assert body["duration"] == 1.0
    assert body["language"] == "en"
    assert body["usage"]["total_tokens"] == 12


def test_batch_rejects_empty_upload(make_client) -> None:
    client = make_client()
    response = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("audio.pcm", b"", "audio/pcm")},
    )
    assert response.status_code == 400


def test_batch_rejects_odd_pcm_length(make_client) -> None:
    client = make_client()
    response = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("audio.pcm", b"\x00\x00\x00", "audio/pcm")},
    )
    assert response.status_code == 400


def test_batch_rejects_audio_over_limit(make_client) -> None:
    client = make_client(max_audio_seconds=1)
    response = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("audio.pcm", b"\x00\x00" * 16001, "audio/pcm")},
    )
    assert response.status_code == 400


def _wav_bytes() -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(b"\x00\x00" * 1600)
    return buffer.getvalue()


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_batch_converts_wav(make_client) -> None:
    client = make_client()
    response = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("speech.wav", _wav_bytes(), "audio/wav")},
    )
    assert response.status_code == 200, response.text
    assert response.json()["text"] == "hello world"


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_batch_converts_octet_stream_with_container_suffix(make_client) -> None:
    # application/octet-stream is ambiguous; a non-PCM suffix must still be
    # decoded by ffmpeg rather than forwarded as headerless samples.
    client = make_client()
    response = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("speech.wav", _wav_bytes(), "application/octet-stream")},
    )
    assert response.status_code == 200, response.text
    assert response.json()["text"] == "hello world"


# ---------------------------------------------------------------------------
# Text-to-speech proxy
# ---------------------------------------------------------------------------
class _FakeTTSResponse:
    status_code = 200
    content = b"RIFF-fake-wav-bytes"
    headers = {"content-type": "audio/wav"}


class _FakeTTSClient:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    async def post(self, url, *, headers=None, json=None, timeout=None):
        self.calls.append({"url": url, "json": json})
        return _FakeTTSResponse()

    async def aclose(self) -> None:
        pass


class _FakeTTSStreamResponse:
    def __init__(
        self,
        chunks: list[bytes] | None = None,
        *,
        status_code: int = 200,
        content_type: str = "text/event-stream",
        body: bytes = b"",
    ) -> None:
        self.chunks = chunks or []
        self.status_code = status_code
        self.headers = {"content-type": content_type}
        self._body = body
        self.closed = False

    async def aiter_raw(self):
        for chunk in self.chunks:
            yield chunk

    async def aread(self) -> bytes:
        return self._body

    async def aclose(self) -> None:
        self.closed = True


class _FakeTTSStreamClient:
    def __init__(self, response: _FakeTTSStreamResponse) -> None:
        self.response = response
        self.calls: list[dict] = []

    def build_request(self, method, url, *, headers=None, json=None, timeout=None):
        self.calls.append({"method": method, "url": url, "json": json})
        return object()

    async def send(self, request, *, stream=False, timeout=None):
        assert stream is True
        return self.response

    async def aclose(self) -> None:
        pass


def test_tts_proxies_to_upstream_with_default_model(make_client, fake_vllm) -> None:
    client = make_client()
    fake = _FakeTTSClient()
    client.app.state.http_client = fake

    response = client.post(
        "/v1/audio/speech",
        json={"input": "Hello world", "voice": "ryan"},
    )

    assert response.status_code == 200
    assert response.content == b"RIFF-fake-wav-bytes"
    assert response.headers["content-type"] == "audio/wav"
    assert fake.calls[0]["url"].startswith(f"http://127.0.0.1:{fake_vllm.port}")
    assert fake.calls[0]["url"].endswith("/v1/audio/speech")
    assert fake.calls[0]["json"]["model"] == "test-model"
    assert fake.calls[0]["json"]["input"] == "Hello world"


def test_tts_uses_dedicated_engine_url_when_configured(make_client) -> None:
    client = make_client(vllm_tts_base_url="http://127.0.0.1:9999")
    fake = _FakeTTSClient()
    client.app.state.http_client = fake

    response = client.post("/v1/audio/speech", json={"input": "hi"})

    assert response.status_code == 200
    assert fake.calls[0]["url"] == "http://127.0.0.1:9999/v1/audio/speech"


def test_tts_model_prefers_tts_state_file(make_client, tmp_path) -> None:
    state = tmp_path / "state-tts.json"
    state.write_text('{"model": "org/tts-model"}')
    client = make_client(admin_state_file_tts=str(state))
    fake = _FakeTTSClient()
    client.app.state.http_client = fake

    assert client.post("/v1/audio/speech", json={"input": "hi"}).status_code == 200
    assert fake.calls[0]["json"]["model"] == "org/tts-model"


def test_tts_upstream_error_is_logged_with_body(make_client, fake_vllm, caplog) -> None:
    import logging

    class _ErrorTTSResponse:
        status_code = 400
        content = b'{"message": "talk too fast"}'
        headers = {"content-type": "application/json"}

    class _FailingTTSClient(_FakeTTSClient):
        async def post(self, url, *, headers=None, json=None, timeout=None):
            self.calls.append({"url": url, "json": json})
            return _ErrorTTSResponse()

    client = make_client()
    client.app.state.http_client = _FailingTTSClient()

    with caplog.at_level(logging.WARNING, logger="app.main"):
        response = client.post(
            "/v1/audio/speech",
            json={"input": "Hello world", "voice": "ryan"},
        )

    assert response.status_code == 400
    assert b"talk too fast" in response.content
    assert any(
        "400" in record.message and "talk too fast" in record.message
        for record in caplog.records
    )


def test_tts_streams_upstream_sse_when_requested(make_client, fake_vllm) -> None:
    client = make_client()
    fake = _FakeTTSStreamClient(
        _FakeTTSStreamResponse([b"data: one\n\n", b"data: two\n\n"])
    )
    client.app.state.http_client = fake

    response = client.post(
        "/v1/audio/speech",
        json={"input": "hi", "stream": True},
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["cache-control"] == "no-cache"
    assert response.headers["x-accel-buffering"] == "no"
    assert response.content == b"data: one\n\ndata: two\n\n"
    assert fake.calls[0]["method"] == "POST"
    assert fake.calls[0]["url"].startswith(f"http://127.0.0.1:{fake_vllm.port}")
    assert fake.calls[0]["url"].endswith("/v1/audio/speech")
    assert fake.calls[0]["json"]["model"] == "test-model"
    assert fake.calls[0]["json"]["stream"] is True
    assert fake.response.closed is True


def test_tts_stream_preserves_upstream_error(make_client) -> None:
    client = make_client()
    fake = _FakeTTSStreamClient(
        _FakeTTSStreamResponse(
            status_code=400,
            content_type="application/json",
            body=b'{"detail": "unknown voice"}',
        )
    )
    client.app.state.http_client = fake

    response = client.post(
        "/v1/audio/speech",
        json={"input": "hi", "stream": True},
    )

    assert response.status_code == 400
    assert response.json() == {"detail": "unknown voice"}
    assert fake.response.closed is True


def test_tts_requires_input(make_client) -> None:
    client = make_client()
    client.app.state.http_client = _FakeTTSClient()

    response = client.post("/v1/audio/speech", json={"voice": "ryan"})
    assert response.status_code == 400


def test_tts_requires_service_key(make_client) -> None:
    client = make_client(service_api_key="secret")
    client.app.state.http_client = _FakeTTSClient()

    assert client.post("/v1/audio/speech", json={"input": "hi"}).status_code == 401
    authed = client.post(
        "/v1/audio/speech",
        json={"input": "hi"},
        headers={"Authorization": "Bearer secret"},
    )
    assert authed.status_code == 200


# ---------------------------------------------------------------------------
# WebSocket authentication
# ---------------------------------------------------------------------------
def test_websocket_auth_via_subprotocol(make_client) -> None:
    client = make_client(service_api_key="secret")
    with client.websocket_connect(
        "/v1/stream",
        subprotocols=["openai-insecure-api-key.secret"],
    ) as websocket:
        assert websocket.receive_json()["type"] == "session.created"


def test_websocket_auth_via_query(make_client) -> None:
    client = make_client(service_api_key="secret")
    with client.websocket_connect("/v1/stream?api_key=secret") as websocket:
        assert websocket.receive_json()["type"] == "session.created"


def test_websocket_rejects_bad_key(make_client) -> None:
    client = make_client(service_api_key="secret")
    with (
        client.websocket_connect("/v1/stream") as websocket,
        pytest.raises(WebSocketDisconnect) as excinfo,
    ):
        websocket.receive_json()
    assert excinfo.value.code == 1008


def test_upstream_down_returns_error(make_settings) -> None:
    # Point at a port that is not listening and use a short connect timeout.
    settings = make_settings(
        vllm_base_url="http://127.0.0.1:1",
        upstream_connect_timeout=1,
    )
    with (
        TestClient(create_app(settings)) as client,
        client.websocket_connect("/v1/stream") as websocket,
    ):
        event = websocket.receive_json()
        assert event["type"] == "error"
        assert "vLLM" in event["error"]
