"""Shared test fixtures.

The fake vLLM server implements just enough of the realtime protocol to test the
gateway: ``session.created``, ``session.update``, appends and final commits that
produce deltas followed by ``transcription.done``.
"""

from __future__ import annotations

import asyncio
import base64
import json
import threading
from typing import Any

import pytest
from fastapi.testclient import TestClient
from websockets.asyncio.server import serve

from app.config import Settings
from app.main import create_app


class FakeVLLM:
    def __init__(self, *, text: str = "hello world") -> None:
        self.text = text
        self.deltas = ["hello", " world"]
        self.received: list[dict[str, Any]] = []
        self.port: int | None = None
        self.error: BaseException | None = None

        self._ready = threading.Event()
        self._thread: threading.Thread | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._stop: asyncio.Event | None = None
        self._server = None

    # -- lifecycle -----------------------------------------------------
    def start(self, timeout: float = 10.0) -> FakeVLLM:
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        if not self._ready.wait(timeout):
            raise RuntimeError(f"Fake vLLM did not start: {self.error!r}")
        if self.error:
            raise RuntimeError(f"Fake vLLM failed: {self.error!r}")
        return self

    def stop(self) -> None:
        if self._loop and self._stop:
            self._loop.call_soon_threadsafe(self._stop.set)
        if self._thread:
            self._thread.join(timeout=10)

    def _run(self) -> None:
        try:
            asyncio.run(self._main())
        except BaseException as exc:  # pragma: no cover - startup failure path
            self.error = exc
            self._ready.set()

    async def _main(self) -> None:
        self._loop = asyncio.get_running_loop()
        self._stop = asyncio.Event()
        async with serve(
            self._handle,
            "127.0.0.1",
            0,
            ping_interval=None,
        ) as server:
            self._server = server
            self.port = server.sockets[0].getsockname()[1]
            self._ready.set()
            await self._stop.wait()

    # -- protocol ------------------------------------------------------
    async def _handle(self, websocket) -> None:
        await websocket.send(
            json.dumps(
                {
                    "type": "session.created",
                    "id": "sess-fake",
                    "created": 0,
                }
            )
        )

        try:
            async for raw in websocket:
                if isinstance(raw, bytes):
                    raw = raw.decode("utf-8", "replace")
                event = json.loads(raw)
                if not isinstance(event, dict):
                    continue
                self.received.append(event)

                event_type = event.get("type")
                if event_type == "input_audio_buffer.append":
                    # Validate that the payload is real base64 PCM.
                    base64.b64decode(event.get("audio", ""))
                elif event_type == "input_audio_buffer.commit" and event.get("final"):
                    for delta in self.deltas:
                        await websocket.send(
                            json.dumps(
                                {"type": "transcription.delta", "delta": delta}
                            )
                        )
                    await websocket.send(
                        json.dumps(
                            {
                                "type": "transcription.done",
                                "text": self.text,
                                "usage": {
                                    "prompt_tokens": 10,
                                    "completion_tokens": 2,
                                    "total_tokens": 12,
                                },
                            }
                        )
                    )
        except Exception:  # pragma: no cover - client disconnect during tests
            pass


def build_settings(fake_vllm, **overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "_env_file": None,
        "vllm_base_url": f"http://127.0.0.1:{fake_vllm.port}",
        "served_model": "test-model",
        "max_sessions": 4,
        "session_acquire_timeout": 2.0,
        "max_audio_seconds": 60,
        "batch_timeout": 15,
        "upstream_connect_timeout": 5,
        "upstream_ping_interval": 0,
        "upstream_ping_timeout": 0,
        "log_level": "WARNING",
    }
    values.update(overrides)
    return Settings(**values)


@pytest.fixture
def fake_vllm():
    server = FakeVLLM().start()
    try:
        yield server
    finally:
        server.stop()


@pytest.fixture
def make_settings(fake_vllm):
    def factory(**overrides: Any) -> Settings:
        return build_settings(fake_vllm, **overrides)

    return factory


@pytest.fixture
def make_client(make_settings):
    clients: list[TestClient] = []

    def factory(**overrides: Any) -> TestClient:
        client = TestClient(create_app(make_settings(**overrides)))
        client.__enter__()
        clients.append(client)
        return client

    try:
        yield factory
    finally:
        for client in clients:
            client.__exit__(None, None, None)
