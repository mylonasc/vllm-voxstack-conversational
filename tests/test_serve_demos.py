"""Tests for scripts/serve-demos.sh.

The script is the documented way to start the standalone browser demos. These
tests assert its CLI contract (help text, check-only exit codes) without
starting any GPU container: a plain ``python -m http.server`` stands in for a
live demo server on a scratch port.
"""

from __future__ import annotations

import os
import socket
import subprocess
import time
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = REPO_ROOT / "scripts" / "serve-demos.sh"


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def run(*args: str, timeout: float = 30.0) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(SCRIPT), *args],
        capture_output=True,
        text=True,
        timeout=timeout,
        cwd=REPO_ROOT,
    )


def test_script_exists_and_is_executable() -> None:
    assert SCRIPT.is_file()
    assert os.access(SCRIPT, os.X_OK)


def test_help_describes_usage() -> None:
    result = run("--help")
    assert result.returncode == 0
    assert "--check-only" in result.stdout
    assert "serve-demos.sh" in result.stdout


def test_check_only_fails_when_down() -> None:
    result = run("--check-only", "--port", str(free_port()))
    assert result.returncode == 1
    assert "serve-demos.sh" in result.stdout


def test_check_only_passes_when_serving() -> None:
    port = free_port()
    server = subprocess.Popen(
        ["python3", "-m", "http.server", str(port), "-d", "examples/browser"],
        cwd=REPO_ROOT,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        deadline = time.time() + 15.0
        while time.time() < deadline:
            probe = run("--check-only", "--port", str(port))
            if probe.returncode == 0 and "STT demo" in probe.stdout:
                break
            time.sleep(0.5)
        else:
            pytest.fail("demo server did not answer in time")
    finally:
        server.terminate()
        server.wait(timeout=15)
