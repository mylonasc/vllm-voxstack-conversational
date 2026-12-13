"""Tests for the TUI compose client (fake docker runner only)."""

from __future__ import annotations

import json

from factory.tui.compose_client import ComposeClient


def _ps_line(name, image, state="running", status="Up 3 hours (healthy)"):
    return json.dumps(
        {"Names": name, "Image": image, "State": state, "Status": status}
    )


def _inspect(name, service, project="voxstack-local", state="running",
             health="healthy", files="/repo/deploy/compose.yaml"):
    return {
        "Name": f"/{name}",
        "Config": {
            "Image": "img",
            "Labels": {
                "com.docker.compose.service": service,
                "com.docker.compose.project": project,
                "com.docker.compose.project.config_files": files,
            },
        },
        "State": {"Status": state, "Health": {"Status": health}},
    }


class FakeRunner:
    """Canned docker responses; records argv lists."""

    def __init__(self, ps_lines=(), inspected=()):
        self.argv_log: list[list[str]] = []
        self.ps_lines = list(ps_lines)
        self.inspected = list(inspected)

    class _Result:
        def __init__(self, stdout="", returncode=0, stderr=""):
            self.stdout = stdout
            self.returncode = returncode
            self.stderr = stderr

    def __call__(self, cmd):
        argv = list(cmd)
        self.argv_log.append(argv)
        if argv[:2] == ["docker", "ps"]:
            return self._Result("\n".join(self.ps_lines))
        if argv[:2] == ["docker", "inspect"]:
            return self._Result(json.dumps(self.inspected))
        if argv[:2] == ["docker", "logs"]:
            return self._Result("line1\nline2\n")
        if argv[:3] == ["docker", "compose", "-p"] or argv[:2] == ["docker", "compose"]:
            return self._Result("")
        raise AssertionError(f"unexpected argv {argv}")


def _client(ps_lines=(), inspected=()):
    return ComposeClient(runner=FakeRunner(ps_lines, inspected))


def test_list_stack_parses_running_and_missing():
    ps = [
        _ps_line("voxstack-vllm-1", "voxstack-vllm:local"),
        _ps_line("other-thing", "nginx:latest"),
    ]
    insp = [_inspect("voxstack-vllm-1", "vllm")]
    rows = {r.service: r for r in _client(ps, insp).list_stack()}
    assert set(rows) == {"vllm", "vllm-tts", "api", "admin", "agent"}
    vllm = rows["vllm"]
    assert vllm.container == "voxstack-vllm-1"
    assert vllm.project == "voxstack-local"
    assert vllm.state == "running"
    assert vllm.health == "healthy"
    assert rows["api"].state == "missing"
    assert rows["api"].container is None


def test_list_stack_unknown_compose_service_ignored():
    ps = [_ps_line("myapp-web-1", "myapp:latest")]
    rows = {r.service: r for r in _client(ps, []).list_stack()}
    assert rows["vllm"].state == "missing"


def test_list_stack_docker_down_returns_missing_rows():
    class _Boom:
        def __call__(self, cmd):
            raise FileNotFoundError("no docker")

    rows = ComposeClient(runner=_Boom()).list_stack()
    assert [r.service for r in rows] == ["vllm", "vllm-tts", "api", "admin", "agent"]
    assert all(r.state == "missing" for r in rows)


def test_service_op_builds_compose_argv():
    runner = FakeRunner(
        [_ps_line("voxstack-api-1", "voxstack-api:local")],
        [_inspect("voxstack-api-1", "api",
                  files="/r/deploy/compose.yaml,/r/compose.factory.yaml")],
    )
    client = ComposeClient(runner=runner)
    result = client.service_op("api", "restart")
    assert result == {"ok": True, "service": "api", "op": "restart"}
    argv = runner.argv_log[-1]
    assert argv[:4] == ["docker", "compose", "-p", "voxstack-local"]
    assert "-f" in argv and "/r/deploy/compose.yaml" in argv
    assert "/r/compose.factory.yaml" in argv
    assert argv[-2:] == ["restart", "api"]


def test_service_op_unknown_service_and_op():
    client = _client()
    assert client.service_op("nope", "stop")["ok"] is False
    assert client.service_op("api", "explode")["ok"] is False


def test_service_op_runner_failure_is_error_dict():
    class _Boom:
        def __call__(self, cmd):
            raise OSError("daemon down")

    result = ComposeClient(runner=_Boom()).service_op("api", "stop")
    assert result["ok"] is False and "daemon down" in result["error"]


def test_up_uses_detected_project_and_files():
    runner = FakeRunner(
        [_ps_line("voxstack-agent-1", "voxstack-agent:local")],
        [_inspect("voxstack-agent-1", "agent", project="proj",
                  files="/r/deploy/compose.yaml")],
    )
    client = ComposeClient(runner=runner)
    assert client.up(["agent"])["ok"] is True
    argv = runner.argv_log[-1]
    assert argv[3] == "proj"
    assert argv[-3:] == ["up", "-d", "agent"]


def test_up_defaults_without_running_containers(tmp_path):
    client = ComposeClient(runner=FakeRunner())
    result = client.up()
    assert result["ok"] is True
    assert result["services"] == ["vllm", "vllm-tts", "api", "admin", "agent"]


def test_down_and_logs():
    runner = FakeRunner(
        [_ps_line("voxstack-admin-1", "voxstack-admin:local")],
        [_inspect("voxstack-admin-1", "admin")],
    )
    client = ComposeClient(runner=runner)
    assert client.down()["ok"] is True
    assert runner.argv_log[-1][-1] == "down"
    assert client.logs("admin") == "line1\nline2\n"
    assert client.logs("vllm") == ""  # no container -> empty
    assert client.logs("nope") == ""


def test_create_store_wires_real_docker_manager():
    from factory.services.docker import DockerServiceManager
    from factory.tui.app import create_store

    assert isinstance(create_store().manager, DockerServiceManager)


def _inspect_custom(name, service, project="vllm-voxstack-conversational"):
    return {
        "Name": f"/{name}",
        "Config": {
            "Image": "engines/pocket-tts",
            "Labels": {
                "com.docker.compose.service": service,
                "com.docker.compose.project": project,
                "com.docker.compose.project.config_files": "/r/deploy/compose.yaml",
            },
        },
        "State": {"Status": "exited", "Health": {"Status": "unknown"}},
    }


def test_extra_services_detected_but_never_missing():
    ps = [_ps_line("vllm-voxstack-conversational-pocket-tts-1", "engines/pocket-tts")]
    insp = [_inspect_custom("vllm-voxstack-conversational-pocket-tts-1", "pocket-tts")]
    client = ComposeClient(runner=FakeRunner(ps, insp), extra_services=("pocket-tts",))
    rows = {r.service: r for r in client.list_stack()}
    assert rows["pocket-tts"].container == "vllm-voxstack-conversational-pocket-tts-1"
    assert rows["pocket-tts"].state == "exited"
    assert "qwen3-asr" not in rows  # undetected extras stay hidden
    assert client.service_op("pocket-tts", "stop")["ok"] is True


def test_extra_services_ignored_without_opt_in():
    ps = [_ps_line("vllm-voxstack-conversational-pocket-tts-1", "engines/pocket-tts")]
    insp = [_inspect_custom("vllm-voxstack-conversational-pocket-tts-1", "pocket-tts")]
    client = ComposeClient(runner=FakeRunner(ps, insp))
    assert "pocket-tts" not in {r.service for r in client.list_stack()}
