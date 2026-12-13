"""Deploy image consistency (arch-debt P0).

Guards the container boot wiring: COPY destinations must match the
``apps.*`` uvicorn entrypoints, the admin image must ship the factory
closure (factory + supervisor + engine ports/capabilities), and the vLLM
entrypoint must target the renamed supervisor module.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path
from uuid import uuid4

import pytest

ROOT = Path(__file__).resolve().parent.parent


def _read(name: str) -> str:
    return (ROOT / "deploy" / name).read_text(encoding="utf-8")


def test_admin_copies_match_entrypoint() -> None:
    text = _read("Dockerfile.admin")
    assert 'CMD ["uvicorn", "apps.admin.main:app"' in text
    assert "COPY apps/__init__.py ./apps/__init__.py" in text
    assert "COPY apps/admin ./apps/admin" in text
    # factory closure: runtimes lazily imports the supervisor, catalog needs
    # engine ports + capability records.
    assert "COPY apps/supervisor ./apps/supervisor" in text
    assert "COPY factory ./factory" in text
    assert "COPY engines" in text
    assert "COPY apps/admin ./admin" not in text


def test_agent_copies_match_entrypoint() -> None:
    text = _read("Dockerfile.agent")
    assert 'CMD ["uvicorn", "apps.agent.main:app"' in text
    assert "COPY apps/__init__.py ./apps/__init__.py" in text
    assert "COPY apps/agent ./apps/agent" in text
    assert "COPY apps/agent ./agent" not in text


def test_vllm_entrypoint_targets_renamed_supervisor() -> None:
    text = _read("Dockerfile.vllm")
    assert "COPY apps/supervisor /opt/vllm-supervisor" in text
    assert "/opt/vllm-supervisor/vllm_supervisor.py" in text
    assert "/opt/vllm-supervisor/supervisor.py" not in text


def test_factory_does_not_eagerly_import_apps() -> None:
    text = (ROOT / "factory" / "__init__.py").read_text(encoding="utf-8")
    assert "from apps" not in text and "import apps" not in text
    runtimes = (ROOT / "factory" / "runtimes.py").read_text(encoding="utf-8")
    # Lazy import inside functions only; no top-level apps import.
    top_level_apps = [
        line
        for line in runtimes.splitlines()
        if (line.startswith("from apps") or line.startswith("import apps"))
    ]
    assert top_level_apps == [], f"eager apps import: {top_level_apps}"


def _docker(*args: str, timeout: float = 30) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["docker", *args], cwd=ROOT, capture_output=True, text=True, timeout=timeout,
    )


def _request(
    container: str, port: int, path: str, body: dict | None = None,
) -> subprocess.CompletedProcess[str]:
    # Probe over the container's own loopback: no host ports or other services.
    return _docker(
        "exec", container, "python", "-c",
        "import sys, urllib.request as u; data = sys.argv[2].encode() or None; "
        "req = u.Request(sys.argv[1], data=data, headers={'Content-Type': 'application/json'}); "
        "print(u.urlopen(req, timeout=3).read().decode())",
        f"http://127.0.0.1:{port}{path}", json.dumps(body) if body is not None else "",
    )


@pytest.mark.docker
@pytest.mark.skipif(os.getenv("DOCKER_TESTS") != "1", reason="Set DOCKER_TESTS=1 to build and boot images")
@pytest.mark.parametrize(("service", "port"), [("admin", 8101), ("agent", 8103)])
def test_cpu_app_image_boots_without_mounts(service: str, port: int) -> None:
    container = f"voxstack-app-smoke-{service}-{uuid4().hex[:12]}"
    image = f"voxstack-app-smoke:{container}"
    try:
        build = _docker("build", "-f", f"deploy/Dockerfile.{service}", "-t", image, ".", timeout=900)
        assert build.returncode == 0, build.stdout + build.stderr

        start = _docker("run", "-d", "--network", "none", "--name", container, image)
        assert start.returncode == 0, start.stderr

        deadline = time.monotonic() + 60
        while True:
            health = _request(container, port, "/health")
            if health.returncode == 0:
                break
            state = _docker("inspect", "-f", "{{.State.Running}}", container)
            if state.stdout.strip() != "true" or time.monotonic() >= deadline:
                logs = _docker("logs", "--tail", "80", container)
                pytest.fail(f"{service} failed to boot: {health.stderr}\n{logs.stdout}\n{logs.stderr}")
            time.sleep(1)
        assert json.loads(health.stdout)["status"] == "ok"

        if service == "admin":
            model = "Qwen/Qwen3-ASR-0.6B-hf"
            response = _request(container, port, "/api/models/plan", {"model": model, "engine": "stt"})
            assert response.returncode == 0, response.stderr
            plan = json.loads(response.stdout)
            assert plan["selection"]["stt_id"] == model
            assert plan["actions"][0] == {
                "kind": "start_service",
                "detail": {"family": "qwen3-asr", "device": "cpu", "model_id": model},
            }
    finally:
        _docker("rm", "-f", container)
        _docker("image", "rm", image)
