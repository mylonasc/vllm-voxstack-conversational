"""Supervisor lifecycle with a fake `vllm serve` (QW3).

The supervisor owns GPU processes, but only pure functions were tested —
the TTS wedge (zombie core, pinned GBs, failed restarts) lives entirely in
the untested ``VLLMManager`` lifecycle. These tests drive it with a stub
``vllm`` executable (real subprocess + real HTTP /health) via PATH
override, so no GPU or model is needed.
"""

from __future__ import annotations

import contextlib
import json
import os
import socket
import stat
import subprocess
import time
from pathlib import Path

import pytest

FAKE_VLLM = """#!/usr/bin/env python3
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

port = 8000
for i, a in enumerate(sys.argv):
    if a == "--port" and i + 1 < len(sys.argv):
        port = int(sys.argv[i + 1])

class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass
    def do_GET(self):
        if self.path == "/health":
            body = b"ok"
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_response(404)
            self.end_headers()

print("fake vllm listening", flush=True)
ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
"""


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.fixture
def fake_vllm_bin(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    bindir = tmp_path / "fakebin"
    bindir.mkdir()
    exe = bindir / "vllm"
    exe.write_text(FAKE_VLLM, encoding="utf-8")
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ.get('PATH', '')}")
    return bindir


def _make_manager(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, port: int):
    from apps.supervisor.vllm_supervisor import VLLMManager

    monkeypatch.setenv("VLLM_PORT", str(port))
    monkeypatch.setenv("ADMIN_STATE_FILE", str(tmp_path / "state.json"))
    monkeypatch.setenv("VLLM_START_TIMEOUT", "30")
    monkeypatch.setenv("VLLM_STOP_TIMEOUT", "2")
    return VLLMManager()


def _wait_until(fn, timeout: float = 15.0, step: float = 0.1):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if fn():
            return True
        time.sleep(step)
    return False


def test_load_reaches_ready_and_unload_frees(
    fake_vllm_bin: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mgr = _make_manager(monkeypatch, tmp_path, _free_port())
    try:
        status = mgr.load({"model": "org/test-model"})
        assert status["phase"] in {"starting", "ready"}
        assert mgr.pid is not None
        assert mgr.command[0] == "vllm"
        assert _wait_until(lambda: mgr.phase == "ready"), (
            f"fake vllm never became ready (phase={mgr.phase} err={mgr.last_error})"
        )
        assert mgr.status()["model"] == "org/test-model"
        # Log pump captured the fake's stdout.
        assert _wait_until(
            lambda: any("fake vllm" in line for line in mgr.logs(50))
        ), f"logs missing fake output: {mgr.logs(50)}"
        # State persisted on ready.
        state_file = Path(os.environ["ADMIN_STATE_FILE"])
        assert _wait_until(state_file.exists), "state file not written on ready"
        saved = json.loads(state_file.read_text(encoding="utf-8"))
        assert saved["model"] == "org/test-model"

        mgr.unload()
        assert mgr.phase == "stopped"
        assert mgr.proc is None
        assert mgr.pid is None
    finally:
        with contextlib.suppress(Exception):
            mgr.unload()


def test_restart_starts_new_process(
    fake_vllm_bin: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mgr = _make_manager(monkeypatch, tmp_path, _free_port())
    try:
        mgr.load({"model": "org/test-model"})
        assert _wait_until(lambda: mgr.phase == "ready")
        first_pid = mgr.pid
        mgr.restart()
        assert _wait_until(lambda: mgr.phase == "ready" and mgr.pid != first_pid), (
            f"restart did not replace process (pid={mgr.pid} first={first_pid})"
        )
        assert mgr.status()["model"] == "org/test-model"
    finally:
        with contextlib.suppress(Exception):
            mgr.unload()


def test_second_load_replaces_first(
    fake_vllm_bin: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mgr = _make_manager(monkeypatch, tmp_path, _free_port())
    try:
        mgr.load({"model": "org/model-a"})
        assert _wait_until(lambda: mgr.phase == "ready")
        first_pid = mgr.pid
        mgr.load({"model": "org/model-b"})
        assert _wait_until(
            lambda: mgr.phase == "ready" and mgr.model == "org/model-b"
        )
        assert mgr.pid != first_pid
    finally:
        with contextlib.suppress(Exception):
            mgr.unload()


def test_state_restore_and_invalid_state_ignored(
    fake_vllm_bin: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apps.supervisor.vllm_supervisor import VLLMManager

    mgr = _make_manager(monkeypatch, tmp_path, _free_port())
    try:
        mgr.load({"model": "org/restore-me"})
        assert _wait_until(lambda: mgr.phase == "ready")
    finally:
        with contextlib.suppress(Exception):
            mgr.unload()
    # A fresh manager with the same state file restores the model.
    mgr2 = VLLMManager()
    restored = mgr2._read_state()
    assert restored is not None and restored["model"] == "org/restore-me"
    # Corrupt state is ignored, never raises.
    Path(os.environ["ADMIN_STATE_FILE"]).write_text("not json", encoding="utf-8")
    assert VLLMManager()._read_state() is None


def test_terminate_escalates_past_sigterm_ignorer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A process ignoring SIGTERM must still die via SIGKILL (covers _terminate)."""
    from apps.supervisor.vllm_supervisor import VLLMManager

    monkeypatch.setenv("VLLM_STOP_TIMEOUT", "0.2")
    monkeypatch.setenv("ADMIN_STATE_FILE", str(tmp_path / "state.json"))
    mgr = VLLMManager()
    proc = subprocess.Popen(
        [
            "python3",
            "-c",
            "import signal, time; "
            "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
            "time.sleep(30)",
        ],
        start_new_session=True,
    )
    try:
        mgr._terminate(proc)
        assert _wait_until(lambda: proc.poll() is not None, timeout=10), (
            "SIGKILL fallback did not kill the TERM-ignoring process"
        )
    finally:
        with contextlib.suppress(Exception):
            proc.kill()


def test_load_failure_sets_error_phase(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apps.supervisor import vllm_supervisor as sup

    mgr = _make_manager(monkeypatch, tmp_path, _free_port())

    def boom(*args, **kwargs):
        raise OSError("no such executable")

    monkeypatch.setattr(sup.subprocess, "Popen", boom)
    with pytest.raises(RuntimeError):
        mgr.load({"model": "org/test-model"})
    assert mgr.phase == "error"
    assert mgr.last_error is not None
