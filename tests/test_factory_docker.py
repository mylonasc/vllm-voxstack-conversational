"""S05: DockerServiceManager unit tests (no real docker) + gated integration.

Every unit test here injects a fake ``runner`` and/or fake ``http_get``; the
real ``docker`` CLI is never invoked. The one real-docker probe at the bottom
is marked ``@pytest.mark.docker`` and skipped unless ``DOCKER_TESTS=1``.
"""

from __future__ import annotations

import os
import subprocess
from types import SimpleNamespace
from typing import Any

import pytest

from factory.services.descriptor import describe_family
from factory.services.docker import DockerServiceManager


def _ok(stdout: str = "") -> SimpleNamespace:
    return SimpleNamespace(returncode=0, stdout=stdout, stderr="")


class FakeRunner:
    """Record each argv; delegate the response to ``handler``."""

    def __init__(self, handler: Any) -> None:
        self.cmds: list[list[str]] = []
        self._handler = handler

    def __call__(self, cmd: Any) -> Any:
        argv = list(cmd)
        self.cmds.append(argv)
        return self._handler(argv)


def _fail(exc: Exception) -> FakeRunner:
    def _handler(argv: list[str]) -> Any:
        raise exc if not isinstance(exc, subprocess.CalledProcessError) else exc

    return FakeRunner(_handler)


# -- start ------------------------------------------------------------


def test_start_cpu_family_has_no_gpus_and_maps_ports() -> None:
    runner = FakeRunner(lambda argv: _ok("cid-cpu-1\n"))
    mgr = DockerServiceManager(runner=runner, http_get=lambda url: (200, b"ok"))

    out = mgr.start("faster-whisper", device="cpu")

    assert out["started"] is True
    assert out["running"] is True
    assert out["family"] == "faster-whisper"
    assert out["name"] == "voxstack-faster-whisper"
    desc = describe_family("faster-whisper")
    assert desc is not None
    assert out["port"] == desc.host_port
    assert out["container_id"] == "cid-cpu-1"

    cmd = runner.cmds[0]
    assert cmd[:3] == ["docker", "run", "-d"]
    assert "--rm" in cmd
    assert cmd[cmd.index("--name") + 1] == "voxstack-faster-whisper"
    assert "-p" in cmd
    assert f"{desc.host_port}:{desc.container_port}" in cmd
    assert "--gpus" not in cmd
    assert cmd[-1] == desc.image


def test_start_cuda_gpu_family_adds_gpus() -> None:
    desc = describe_family("nemotron-streaming")
    assert desc is not None
    assert desc.gpu_class == "exclusive-gpu"

    runner = FakeRunner(lambda argv: _ok("cid-gpu-1\n"))
    mgr = DockerServiceManager(runner=runner, http_get=lambda url: (200, b"ok"))

    out = mgr.start("nemotron-streaming", device="cuda")
    assert out["started"] is True
    cmd = runner.cmds[0]
    assert cmd[:3] == ["docker", "run", "-d"]
    assert "--gpus" in cmd
    assert cmd[cmd.index("--gpus") + 1] == "all"

    # Same image on cpu must not request GPUs ...
    runner_cpu = FakeRunner(lambda argv: _ok("cid\n"))
    mgr_cpu = DockerServiceManager(runner=runner_cpu, http_get=lambda url: (200, b"ok"))
    mgr_cpu.start("nemotron-streaming", device="cpu")
    assert "--gpus" not in runner_cpu.cmds[0]

    # ... and an unsupported CUDA request must not invoke Docker at all.
    runner_fw = FakeRunner(lambda argv: _ok("cid\n"))
    mgr_fw = DockerServiceManager(runner=runner_fw, http_get=lambda url: (200, b"ok"))
    failed = mgr_fw.start("faster-whisper", device="cuda")
    assert not failed["started"] and "use cpu" in failed["error"]
    assert runner_fw.cmds == []


def test_start_passes_extra_env() -> None:
    runner = FakeRunner(lambda argv: _ok("cid\n"))
    mgr = DockerServiceManager(runner=runner, http_get=lambda url: (200, b"ok"))
    out = mgr.start(
        "faster-whisper", device="cpu", extra_env={"WHISPER_MODEL_SIZE": "small"}
    )
    assert out["started"] is True
    cmd = runner.cmds[0]
    assert "WHISPER_MODEL_SIZE=small" in cmd


def test_wait_ready_requires_the_selected_variant() -> None:
    model_id = "Qwen/Qwen3-ASR-0.6B-hf"
    body = b'{"data":[{"id":"Qwen/Qwen3-ASR-1.7B-hf"}]}'

    def http_get(url: str) -> tuple[int, bytes]:
        return 200, body if url.endswith("/v1/models") else b"{}"

    mgr = DockerServiceManager(http_get=http_get)
    assert not mgr.wait_ready("qwen3-asr", timeout=0, model_id=model_id)
    body = b'{"data":[{"id":"Qwen/Qwen3-ASR-0.6B-hf"}]}'
    assert mgr.wait_ready("qwen3-asr", timeout=0, model_id=model_id)


def test_start_failure_returns_error_dict() -> None:
    def _handler(argv: list[str]) -> Any:
        raise subprocess.CalledProcessError(1, argv, output="", stderr="boom")

    mgr = DockerServiceManager(
        runner=FakeRunner(_handler), http_get=lambda url: (200, b"ok")
    )
    out = mgr.start("faster-whisper", device="cpu")
    assert out["started"] is False
    assert out["running"] is False
    assert out["family"] == "faster-whisper"
    assert "boom" in str(out["error"])


def test_start_docker_missing_returns_error_dict() -> None:
    mgr = DockerServiceManager(
        runner=_fail(FileNotFoundError(2, "docker")),
        http_get=lambda url: (200, b"ok"),
    )
    out = mgr.start("faster-whisper", device="cpu")
    assert out["started"] is False
    assert out["running"] is False
    assert out["error"]


def test_start_unknown_family_returns_error_without_running_docker() -> None:
    runner = FakeRunner(lambda argv: _ok("cid\n"))
    mgr = DockerServiceManager(runner=runner, http_get=lambda url: (200, b"ok"))
    out = mgr.start("no-such-family", device="cpu")
    assert out["started"] is False
    assert out["error"]
    assert runner.cmds == []


# -- stop -------------------------------------------------------------


def test_stop_issues_rm_f() -> None:
    runner = FakeRunner(lambda argv: _ok(""))
    mgr = DockerServiceManager(runner=runner, http_get=lambda url: (200, b"ok"))
    out = mgr.stop("faster-whisper")
    assert out["stopped"] is True
    assert out["running"] is False
    assert out["family"] == "faster-whisper"
    assert runner.cmds == [["docker", "rm", "-f", "voxstack-faster-whisper"]]


def test_stop_failure_returns_error_dict() -> None:
    def _handler(argv: list[str]) -> Any:
        raise subprocess.CalledProcessError(
            1, argv, output="", stderr="no such container"
        )

    mgr = DockerServiceManager(
        runner=FakeRunner(_handler), http_get=lambda url: (200, b"ok")
    )
    out = mgr.stop("faster-whisper")
    assert out["stopped"] is False
    assert out["error"]


# -- status -----------------------------------------------------------


def test_status_running_true_via_inspect_and_health() -> None:
    seen: list[str] = []

    def _http(url: str) -> tuple[int, bytes]:
        seen.append(url)
        return 200, b'{"status":"ok"}'

    runner = FakeRunner(lambda argv: _ok('true runc [{"Driver":"nvidia"}]\n'))
    mgr = DockerServiceManager(runner=runner, http_get=_http)
    desc = describe_family("faster-whisper")
    assert desc is not None

    info = mgr.status("faster-whisper")
    assert info["running"] is True
    assert info["device"] == "cuda"
    assert info["family"] == "faster-whisper"
    assert info["port"] == desc.host_port
    assert info["health"] == "ok"
    assert seen == [f"http://127.0.0.1:{desc.host_port}/health"]
    assert runner.cmds[0][:3] == ["docker", "inspect", "-f"]


def test_status_running_false_skips_health_probe() -> None:
    seen: list[str] = []
    runner = FakeRunner(lambda argv: _ok("false\n"))
    mgr = DockerServiceManager(
        runner=runner,
        http_get=lambda url: seen.append(url) or (200, b"ok"),  # type: ignore[return-value]
    )
    info = mgr.status("faster-whisper")
    assert info["running"] is False
    assert info["health"] == "unknown"
    assert seen == []


def test_status_inspect_failure_means_not_running() -> None:
    def _handler(argv: list[str]) -> Any:
        raise subprocess.CalledProcessError(
            1, argv, output="", stderr="no such container"
        )

    mgr = DockerServiceManager(
        runner=FakeRunner(_handler), http_get=lambda url: (200, b"ok")
    )
    assert mgr.status("faster-whisper")["running"] is False

    missing = DockerServiceManager(
        runner=_fail(FileNotFoundError(2, "docker")),
        http_get=lambda url: (200, b"ok"),
    )
    assert missing.status("faster-whisper")["running"] is False


def test_status_unknown_family() -> None:
    runner = FakeRunner(lambda argv: _ok("true\n"))
    mgr = DockerServiceManager(runner=runner, http_get=lambda url: (200, b"ok"))
    info = mgr.status("no-such-family")
    assert info["running"] is False
    assert info["error"]


# -- wait_ready --------------------------------------------------------


def test_wait_ready_true_on_second_poll(monkeypatch: pytest.MonkeyPatch) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr(
        "factory.services.docker.time.sleep", lambda s: sleeps.append(s)
    )

    calls: list[str] = []
    responses = iter([(503, b"starting"), (200, b"ready")])

    def _http(url: str) -> tuple[int, bytes]:
        calls.append(url)
        return next(responses)

    mgr = DockerServiceManager(runner=FakeRunner(lambda argv: _ok("")), http_get=_http)
    desc = describe_family("faster-whisper")
    assert desc is not None

    assert mgr.wait_ready("faster-whisper", timeout=30.0) is True
    assert calls == [desc.ready_url, desc.ready_url]
    assert sleeps == [2.0]


def test_wait_ready_false_on_timeout() -> None:
    mgr = DockerServiceManager(
        runner=FakeRunner(lambda argv: _ok("")),
        http_get=lambda url: (503, b"starting"),
    )
    assert mgr.wait_ready("faster-whisper", timeout=0.5) is False


def test_wait_ready_unknown_family_is_false() -> None:
    mgr = DockerServiceManager(
        runner=FakeRunner(lambda argv: _ok("")),
        http_get=lambda url: (200, b"ok"),
    )
    assert mgr.wait_ready("no-such-family", timeout=0.1) is False


# -- logs --------------------------------------------------------------


def test_logs_tails() -> None:
    runner = FakeRunner(lambda argv: _ok("line1\nline2\nline3\n"))
    mgr = DockerServiceManager(runner=runner, http_get=lambda url: (200, b"ok"))

    body = mgr.logs("faster-whisper", tail=200)
    assert "line3" in body
    assert runner.cmds[0] == [
        "docker",
        "logs",
        "--tail",
        "200",
        "voxstack-faster-whisper",
    ]

    body_lines = mgr.logs("faster-whisper", lines=1)
    assert "line1" in body_lines
    assert runner.cmds[1] == [
        "docker",
        "logs",
        "--tail",
        "1",
        "voxstack-faster-whisper",
    ]


def test_logs_failure_returns_empty_string() -> None:
    def _handler(argv: list[str]) -> Any:
        raise subprocess.CalledProcessError(
            1, argv, output="", stderr="no such container"
        )

    mgr = DockerServiceManager(
        runner=FakeRunner(_handler), http_get=lambda url: (200, b"ok")
    )
    assert mgr.logs("faster-whisper") == ""


# -- protocol surface ---------------------------------------------------


def test_implements_service_manager_protocol() -> None:
    import inspect

    from factory.services.manager import ServiceManager

    for name in ("list_services", "status", "start", "stop", "logs", "wait_ready"):
        assert hasattr(DockerServiceManager, name), name
        assert callable(getattr(DockerServiceManager, name)), name
    params = inspect.signature(DockerServiceManager.start).parameters
    assert set(params) >= {"family", "device", "extra_env"}
    assert "tail" in inspect.signature(DockerServiceManager.logs).parameters
    assert set(
        ServiceManager.__abstractmethods__
        if hasattr(ServiceManager, "__abstractmethods__")
        else set()
    ) <= {
        "list_services",
        "status",
        "start",
        "stop",
        "logs",
        "wait_ready",
    }


# -- real docker (gated) -------------------------------------------------


@pytest.mark.docker
@pytest.mark.skipif(
    os.getenv("DOCKER_TESTS") != "1",
    reason="Set DOCKER_TESTS=1 to run real-docker tests",
)
def test_real_docker_status_best_effort() -> None:
    mgr = DockerServiceManager()
    info = mgr.status("faster-whisper")
    assert info["family"] == "faster-whisper"
    assert isinstance(info["running"], bool)
    services = mgr.list_services()
    assert isinstance(services, list)
    assert any(s["family"] == "faster-whisper" for s in services)
