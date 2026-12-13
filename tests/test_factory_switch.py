from __future__ import annotations

import json
import os
import socket
import subprocess
from uuid import uuid4

import pytest

from factory import switch
from factory.controller import Selection

LIBRA = "Ekam/Libra-TTS"


def test_switch_preview_is_offline_and_rejects_gpu_model(monkeypatch, capsys) -> None:
    def unexpected(*args, **kwargs):
        pytest.fail("preview touched Docker")

    monkeypatch.setattr(switch, "_run", unexpected)
    assert switch.main(["--project", "demo", "--tts", LIBRA]) == 0
    assert json.loads(capsys.readouterr().out)["applied"] is False
    assert switch.main(["--project", "demo", "--stt", "mistralai/Voxtral-Mini-4B-Realtime-2602"]) == 2


@pytest.mark.parametrize(("owner", "device"), [("unexpected", False), ("match", True)])
def test_switch_refuses_unowned_or_gpu_containers(monkeypatch, owner, device) -> None:
    calls = []

    def run(argv, env):
        calls.append(argv)
        if argv[1] == "ps":
            return "stable-id"
        return json.dumps([{
            "Config": {"Labels": {switch.PROJECT: "demo", switch.OWNER: owner}},
            "HostConfig": {"DeviceRequests": [{}] if device else []},
        }])

    monkeypatch.setattr(switch, "_run", run)
    with pytest.raises(RuntimeError, match="refusing to switch"):
        switch.owned_containers("demo", "match", {})
    assert calls == [["docker", "ps", "-aq", "--filter", f"label={switch.PROJECT}=demo"],
                     ["docker", "inspect", "stable-id"]]


def test_switch_refuses_remote_daemon_and_busy_port() -> None:
    with pytest.raises(RuntimeError, match="local Docker"):
        switch._require_local_daemon({"DOCKER_HOST": "ssh://elsewhere"})
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        with pytest.raises(RuntimeError, match="Gateway port"):
            switch._preflight_port(listener.getsockname()[1], [])


@pytest.mark.parametrize("failed", [False, True])
def test_switch_builds_then_stops_exact_ids_and_requires_identity(tmp_path, monkeypatch, failed) -> None:
    events = []
    monkeypatch.delenv("VOXSTACK_HF_CACHE", raising=False)
    monkeypatch.setattr(switch, "_require_local_daemon", lambda env: None)
    monkeypatch.setattr(switch, "owned_containers", lambda *args: [
        {"Id": "owned-old", "Config": {"Labels": {switch.SERVICE: "qwen3-asr"}}, "State": {"Running": True}},
    ])
    model = "wrong model" if failed else LIBRA
    clock = iter([0, 2])
    monkeypatch.setattr(switch.time, "monotonic", lambda: next(clock))

    def run(argv, env, **kwargs):
        command = argv[1] if argv[1] != "compose" else argv[12]
        events.append(command)
        if command in {"stop", "rm"}:
            assert argv == ["docker", command, "owned-old"]
        if command == "config":
            return json.dumps({"services": {"api": {"depends_on": {"libra-tts": {}}}, "libra-tts": {}}})
        if command == "exec":
            return json.dumps({"ready": {"status": "ready"}, "inventory": {"managed": True, "data": [
                {"id": "libra-tts", "role": "tts", "model": model, "status": "ready"},
            ]}})
        return "127.0.0.1:34567" if command == "port" else ""

    monkeypatch.setattr(switch, "_run", run)
    selection = Selection(tts_id=LIBRA, tts_device="cpu")
    good = tmp_path / "demo" / "last-good.json"
    if failed:
        with pytest.raises(RuntimeError, match="Retry the previous selection"):
            switch.apply_switch("demo", selection, 0, tmp_path, 1)
        assert not good.exists() and "rm" not in events
    else:
        assert switch.apply_switch("demo", selection, 0, tmp_path, 1) == "127.0.0.1:34567"
        assert json.loads(good.read_text())["tts"] == LIBRA
        assert events == ["config", "build", "stop", "up", "exec", "rm", "port"]


@pytest.mark.docker
@pytest.mark.skipif(os.getenv("CPU_PAIR_E2E") != "1", reason="Set CPU_PAIR_E2E=1 to run real CPU engines")
def test_owned_cpu_project_switches_from_pair_to_tts(tmp_path) -> None:
    project = "voxstack-switch-test-" + uuid4().hex[:12]
    candidate = tmp_path / project / "candidate.yaml"
    env = {key: value for key, value in os.environ.items() if not key.startswith("COMPOSE_")}
    env["VOXSTACK_SWITCH_PORT"] = "0"
    prefix = ["docker", "compose", "--env-file", "/dev/null", "-p", project,
              "-f", str(switch.ROOT / "deploy/compose.yaml"), "-f", str(candidate),
              "-f", str(switch.ROOT / "deploy/switch.compose.yaml")]
    try:
        stt = "Qwen/Qwen3-ASR-1.7B-hf"
        for model in (stt, None):
            selection = Selection(stt_id=model, tts_id=LIBRA, stt_device="cpu", tts_device="cpu")
            assert switch.apply_switch(project, selection, 0, tmp_path, 300).startswith("127.0.0.1:")
        assert json.loads((candidate.parent / "last-good.json").read_text())["stt"] is None
        token = (candidate.parent / "owner").read_text()
        owned = switch.owned_containers(project, token, env)
        assert {item["Config"]["Labels"][switch.SERVICE] for item in owned} == {"api", "libra-tts"}
        assert all(item["State"]["Running"] for item in owned)
    finally:
        if candidate.exists():
            subprocess.run([*prefix, "down", "--volumes"], env=env, check=True, timeout=90)
        subprocess.run(["docker", "image", "rm", *(f"voxstack-switch-{project}:{service}"
                       for service in ("api", "libra-tts", "qwen3-asr"))], capture_output=True, timeout=30)
