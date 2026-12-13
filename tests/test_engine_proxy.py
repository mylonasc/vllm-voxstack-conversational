"""Gateway /engines/* proxy tests (in-process stdlib engine, real HTTP)."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest
from starlette.websockets import WebSocketDisconnect

STATE: dict = {"hits": 0}


class EngineHandler(BaseHTTPRequestHandler):
    server_version = "test-engine/1"

    def log_message(self, *args: object) -> None:
        pass

    def _json(self, code: int, payload: Any, content_type: str = "application/json") -> None:
        body = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        STATE["hits"] += 1
        path = self.path.split("?", 1)[0]
        if path in {"/asr/ready", "/tts/ready", "/ready"}:
            code = STATE.get("ready", 200)
            self._json(code, {"status": "ready" if code == 200 else "warming"})
        elif path in {"/asr/v1/models", "/tts/v1/models", "/v1/models"}:
            tts = path.startswith("/tts")
            model = "Ekam/Libra-TTS" if tts else STATE.get("stt_model", "Qwen/Qwen3-ASR-0.6B-hf")
            caps = {"tasks": ["synthesize"], "voices": ["nina"], "languages": ["en"]} if tts else {
                "tasks": ["transcribe-batch"],
            }
            self._json(200, {"data": [{"id": model, "capabilities": caps}]})
        elif path == "/health":
            self._json(200, {"status": "ok"})
        elif self.path.startswith("/boom"):
            self._json(500, {"message": "engine blew up", "code": "internal",
                             "retryable": False})
        elif self.path.startswith("/stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for i in range(3):
                self.wfile.write(f"data: {{\"n\": {i}}}\n\n".encode())
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")
        elif self.path.startswith("/models"):
            self._json(200, {"object": "list", "data": []})
        else:
            self._json(404, {"message": "nope", "code": "internal", "retryable": False})

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0") or 0)
        body = self.rfile.read(length)
        path = self.path.split("?", 1)[0]
        STATE["hits"] += 1
        if path == "/asr/v1/audio/transcriptions":
            STATE["asr_body"] = body
            self._json(200, {"text": "bound transcription"})
        elif path == "/tts/v1/audio/speech":
            STATE["tts_body"] = json.loads(body)
            if STATE["tts_body"].get("stream"):
                self._json(200, b'data: {"audio":"AAE=","sample_rate":24000}\n\n', "text/event-stream")
            else:
                self._json(200, b"WAV", "audio/wav")
        elif path.startswith("/echo"):
            self.send_response(200)
            self.send_header("Content-Type", self.headers.get("Content-Type", "text/plain"))
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path.startswith("/upload"):
            self._json(200, {"size": len(body),
                             "content_type": self.headers.get("Content-Type", "")})
        else:
            self._json(404, {"message": "nope", "code": "internal", "retryable": False})


@pytest.fixture()
def engine_url() -> str:
    server = ThreadingHTTPServer(("127.0.0.1", 0), EngineHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.shutdown()
        thread.join(timeout=5)


@pytest.fixture(autouse=True)
def reset_state():
    STATE.clear()
    STATE["hits"] = 0
    yield


def test_list_shows_only_configured_engines_without_private_urls(make_client, engine_url) -> None:
    client = make_client(engine_base_urls={"faster-whisper": engine_url})
    body = client.get("/engines").json()
    by_id = {entry["id"]: entry for entry in body["data"]}
    assert all("url" not in entry for entry in by_id.values())
    assert by_id["faster-whisper"]["role"] == "stt"
    assert by_id["faster-whisper"]["runtime"] == "custom-harness"
    assert by_id["faster-whisper"]["status"] == "ready"
    # Residents are part of the same inventory (not proxy targets).
    assert by_id["voxtral"]["role"] == "stt"
    assert by_id["voxtral"]["runtime"] == "vllm"
    assert by_id["qwen3-tts"]["role"] == "tts"
    assert by_id["qwen3-tts"]["runtime"] == "vllm-omni"
    assert set(by_id) == {"voxtral", "qwen3-tts", "faster-whisper"}


@pytest.fixture()
def bound_client(make_client, engine_url):
    return make_client(engine_bindings=[
        {"id": "qwen3-asr", "role": "stt", "model": "Qwen/Qwen3-ASR-0.6B-hf",
         "base_url": engine_url + "/asr", "runtime": "custom-harness"},
        {"id": "libra-tts", "role": "tts", "model": "Ekam/Libra-TTS",
         "base_url": engine_url + "/tts", "runtime": "custom-harness", "default_language": "en"},
    ])


def test_binding_drives_discovery_and_canonical_dispatch(bound_client) -> None:
    inventory = {row["id"]: row for row in bound_client.get("/engines").json()["data"]}
    assert set(inventory) == {"qwen3-asr", "libra-tts"}
    assert all(row["default"] and row["status"] == "ready" for row in inventory.values())
    assert inventory["libra-tts"]["capabilities"]["voices"] == ["nina"]
    assert bound_client.get("/ready").status_code == 200
    assert {row["id"] for row in bound_client.get("/v1/models").json()["data"]} == {
        "Qwen/Qwen3-ASR-0.6B-hf", "Ekam/Libra-TTS",
    }
    response = bound_client.post("/v1/audio/transcriptions", files={"file": ("clip.pcm", b"\0\1" * 20)})
    assert response.json() == {"text": "bound transcription"}
    assert b"RIFF" in STATE["asr_body"] and b"Qwen/Qwen3-ASR-0.6B-hf" in STATE["asr_body"]
    response = bound_client.post("/v1/audio/speech", json={"input": "hello", "engine": "libra-tts"})
    assert response.content == b"WAV"
    assert STATE["tts_body"] == {"input": "hello", "model": "Ekam/Libra-TTS", "voice": "nina", "language": "en"}
    response = bound_client.post("/v1/audio/speech", json={"input": "hello", "stream": True})
    assert response.headers["content-type"].startswith("text/event-stream")
    assert '"audio":"AAE="' in response.text


def test_binding_rejects_wrong_model_and_batch_only_websocket(bound_client) -> None:
    response = bound_client.post("/v1/audio/speech", json={"input": "hello", "model": "wrong"})
    assert response.status_code == 400
    assert "tts_body" not in STATE
    STATE["stt_model"] = "Qwen/Qwen3-ASR-1.7B-hf"
    assert bound_client.get("/ready").status_code == 503
    response = bound_client.post("/v1/audio/transcriptions", files={"file": ("clip.pcm", b"\0\1")})
    assert response.status_code == 503 and "model_mismatch" in response.json()["message"]
    assert "asr_body" not in STATE
    STATE.pop("stt_model")
    with pytest.raises(WebSocketDisconnect) as exc, bound_client.websocket_connect("/v1/stream") as ws:
        ws.receive_text()
    assert exc.value.code == 1008


def test_loading_default_does_not_dispatch(bound_client) -> None:
    STATE["ready"] = 503
    inventory = bound_client.get("/engines").json()
    assert inventory["managed"] is True
    assert all(row["status_detail"] == "Readiness probe returned HTTP 503." for row in inventory["data"])
    assert bound_client.get("/v1/models").json()["data"] == []
    assert bound_client.get("/ready").json()["engines"]["libra-tts"] == "loading"
    reply = bound_client.post("/v1/audio/speech", json={"input": "hello"})
    assert reply.status_code == 503 and reply.json()["retryable"] is True
    assert "tts_body" not in STATE


@pytest.mark.parametrize("update", [{"model": "other"}, {"session": {"model": "other"}}])
def test_bound_realtime_does_not_forward_model_changes(make_client, fake_vllm, monkeypatch, update) -> None:
    from app.engine_inventory import ObservedEngine

    async def ready(settings, client, binding):
        return ObservedEngine(binding, "ready", binding.model, {"tasks": ["transcribe-streaming"]})

    monkeypatch.setattr("app.main.observe", ready)
    client = make_client(engine_bindings=[{
        "id": "voxtral", "role": "stt", "model": "bound-model", "runtime": "vllm",
        "base_url": f"http://127.0.0.1:{fake_vllm.port}",
    }])
    with pytest.raises(WebSocketDisconnect) as exc, client.websocket_connect("/v1/realtime") as ws:
        assert ws.receive_json()["type"] == "session.created"
        ws.send_json({"type": "session.update", **update})
        ws.receive_text()
    assert exc.value.code == 1008
    assert fake_vllm.received == []


def test_unknown_family_is_404(make_client, engine_url) -> None:
    client = make_client(engine_base_urls={"faster-whisper": engine_url})
    response = client.get("/engines/nope/health")
    assert response.status_code == 404
    assert response.json()["code"] == "unsupported_capability"


def test_get_passthrough_with_query(make_client, engine_url) -> None:
    client = make_client(engine_base_urls={"faster-whisper": engine_url})
    response = client.get("/engines/faster-whisper/health?x=1")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_post_json_round_trip(make_client, engine_url) -> None:
    client = make_client(engine_base_urls={"faster-whisper": engine_url})
    payload = {"input": "hi", "voice": "ryan"}
    response = client.post("/engines/faster-whisper/echo", json=payload)
    assert response.status_code == 200
    assert response.json() == payload
    assert response.headers["content-type"] == "application/json"


def test_multipart_upload_passthrough(make_client, engine_url) -> None:
    client = make_client(engine_base_urls={"faster-whisper": engine_url})
    blob = b"\x00\x01" * 500
    response = client.post(
        "/engines/faster-whisper/upload",
        files={"file": ("c.pcm", blob, "audio/x-pcm")},
        data={"language": "en"},
    )
    assert response.status_code == 200
    assert response.json()["size"] > len(blob)


def test_sse_stream_passthrough(make_client, engine_url) -> None:
    client = make_client(engine_base_urls={"faster-whisper": engine_url})
    response = client.get("/engines/faster-whisper/stream")
    assert response.status_code == 200
    assert "text/event-stream" in response.headers["content-type"]
    assert response.text.count("data: ") == 4
    assert response.text.strip().endswith("[DONE]")


def test_upstream_error_passes_through(make_client, engine_url) -> None:
    client = make_client(engine_base_urls={"faster-whisper": engine_url})
    response = client.get("/engines/faster-whisper/boom")
    assert response.status_code == 500
    assert response.json()["code"] == "internal"


def test_oversize_rejected_before_upstream(make_client, engine_url) -> None:
    client = make_client(engine_base_urls={"faster-whisper": engine_url},
                         max_upload_bytes=10)
    response = client.post("/engines/faster-whisper/echo", content=b"x" * 100)
    assert response.status_code == 413
    assert response.json()["code"] == "audio_too_long"
    assert STATE["hits"] == 0


def test_unreachable_engine_is_502(make_client) -> None:
    client = make_client(engine_base_urls={"nemotron-streaming": "http://127.0.0.1:9"})
    response = client.get("/engines/nemotron-streaming/health")
    assert response.status_code == 502
    body = response.json()
    assert body["code"] == "internal" and body["retryable"] is True


def test_proxy_requires_gateway_key(make_client, engine_url) -> None:
    client = make_client(service_api_key="secret",
                         engine_base_urls={"faster-whisper": engine_url})
    assert client.get("/engines/faster-whisper/health").status_code == 401
    ok = client.get("/engines/faster-whisper/health",
                    headers={"Authorization": "Bearer secret"})
    assert ok.status_code == 200
