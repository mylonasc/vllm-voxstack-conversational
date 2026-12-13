"""Gateway /engines/* proxy tests (in-process stdlib engine, real HTTP)."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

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
        if path == "/health":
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
        if path.startswith("/echo"):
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
    STATE["hits"] = 0
    yield


def test_list_shows_configured_and_default_urls(make_client, engine_url) -> None:
    client = make_client(engine_base_urls={"faster-whisper": engine_url})
    body = client.get("/engines").json()
    by_id = {entry["id"]: entry for entry in body["data"]}
    assert by_id["faster-whisper"]["url"] == engine_url
    assert by_id["faster-whisper"]["role"] == "stt"
    assert by_id["faster-whisper"]["runtime"] == "custom-harness"
    assert by_id["pocket-tts"]["url"] == "http://127.0.0.1:8016"
    assert by_id["pocket-tts"]["role"] == "tts"
    # Residents are part of the same inventory (not proxy targets).
    assert by_id["voxtral"]["role"] == "stt"
    assert by_id["voxtral"]["runtime"] == "vllm"
    assert by_id["qwen3-tts"]["role"] == "tts"
    assert by_id["qwen3-tts"]["runtime"] == "vllm-omni"
    assert len(by_id) == 9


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
