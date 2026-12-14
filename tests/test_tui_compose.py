"""Compose discovery and exact-target controls; no live Docker mutations."""

import json
from subprocess import CompletedProcess

import pytest

from factory.tui.compose_client import ComposeClient, StackService

BASE = "/repo/deploy/compose.yaml"


def container(project, service, *, state="running", files=BASE, oneoff="False"):
    name = f"{project}-{service}"
    return {
        "Id": f"id-{name}", "Name": f"/{name}",
        "Config": {"Labels": {f"com.docker.compose.{key}": value for key, value in {
            "project": project, "service": service, "project.config_files": files,
            "project.environment_file": "/repo/deploy/.env", "oneoff": oneoff,
        }.items()}},
        "State": {"Status": state, "Health": {"Status": "healthy"}},
    }


class Runner:
    def __init__(self, *items):
        self.items = items
        self.calls = []

    def __call__(self, argv):
        self.calls.append(argv)
        if argv[1] == "ps":
            assert "-aq" in argv
            out = "\n".join(item["Id"] for item in self.items)
        elif argv[1:3] == ["container", "inspect"]:
            out = json.dumps(self.items)
        elif argv[1] == "logs":
            return CompletedProcess(argv, 0, "stdout\n", "stderr\n")
        else:
            out = ""
        return CompletedProcess(argv, 0, out, "")


def test_discovery_and_exact_target_with_duplicate_service():
    runner = Runner(container("a", "agent"), container("b", "agent", state="exited"),
                    container("foreign", "agent", files="/another/compose.yaml"),
                    container("oneoff", "api", oneoff="True"),
                    container("b", "kyutai-stt", state="exited"))
    client = ComposeClient(runner, "/repo", ("kyutai-stt",))
    rows = {row.target: row for row in client.list_stack()}
    assert {row.project for row in rows.values()} == {"a", "b"}
    assert rows["a/agent"].health == "healthy"
    assert rows["b/agent"].state == "exited"
    selected = rows["b/kyutai-stt"]
    for op, command in [("up", "start"), ("stop", "stop"), ("restart", "restart")]:
        assert client.service_op(selected, op)["ok"]
        assert runner.calls[-1] == ["docker", command, "--", "id-b-kyutai-stt"]
    assert client.logs(selected) == "stdout\nstderr\n"


def test_create_missing_and_down_use_selected_project_files():
    runner = Runner(container("a", "api"), container("b", "api", files=BASE + ",/override.yaml"))
    client = ComposeClient(runner, "/repo")
    row = next(r for r in client.list_stack() if r.target == "b/agent")
    assert row.state == "missing"
    prefix = ["docker", "compose", "-p", "b", "--env-file", "/repo/deploy/.env",
              "-f", BASE, "-f", "/override.yaml"]
    assert not client.service_op(row, "stop")["ok"]
    assert client.service_op(row, "up")["ok"]
    assert runner.calls[-1] == [*prefix, "up", "-d", "agent"]
    assert client.down(row)["ok"]
    assert runner.calls[-1] == [*prefix, "down"]
    runner.items = ()
    assert not client.down(row)["ok"]
    assert runner.calls[-1][1] == "ps"


def test_docker_error_is_not_an_empty_stack():
    def fail(cmd):
        return CompletedProcess(cmd, 1, "", "daemon down")

    with pytest.raises(RuntimeError, match="daemon down"):
        ComposeClient(fail).list_stack()


def test_resident_logs_and_inventory_use_exact_containers():
    resident = StackService("vllm-tts", "mixed", (), "running", "tts", "tts-id")
    gateway = StackService("api", "mixed", (), "running", "api", "api-id")
    calls = []

    def run(cmd):
        calls.append(cmd)
        if cmd[1] == "logs":
            return CompletedProcess(cmd, 0, "supervisor startup\n", "")
        if cmd[2] == "tts-id":
            return CompletedProcess(cmd, 0, "\x1b[31mmodel child logs\x1b[0m\n", "")
        return CompletedProcess(cmd, 0, '{"inventory": {"data": []}, "hosts": {}}', "")

    client = ComposeClient(run)
    assert "--- vLLM model logs ---\nmodel child logs" in client.logs(resident)
    assert calls[0] == ["docker", "logs", "--tail", "200", "--", "tts-id"]
    assert calls[1][:4] == ["docker", "exec", "tts-id", "python3"]
    assert client.gateway_status(gateway, inventory_only=True)["inventory"]["data"] == []
    assert calls[2][:4] == ["docker", "exec", "api-id", "python3"]
    assert "/engines" in calls[2][-1]


def test_missing_service_creation_refuses_a_stale_target():
    runner = Runner()
    client = ComposeClient(runner, "/repo")
    agent = next(row for row in client.list_stack() if row.service == "agent")
    runner.items = (container("voxstack-local", "agent", files="/other/compose.yaml"),)
    assert not client.service_op(agent, "up")["ok"]
    assert not any(call[1] == "compose" for call in runner.calls)


def test_create_store_wires_real_docker_manager():
    from factory.services.docker import DockerServiceManager
    from factory.tui.app import create_store

    assert isinstance(create_store().manager, DockerServiceManager)
