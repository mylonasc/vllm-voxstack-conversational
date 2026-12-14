"""Exercise the TUI deployment recipe and guardrails without starting containers."""

import json
import subprocess
from pathlib import Path
from unittest.mock import Mock

import pytest

from app.adapters.qwen_tts import Qwen3TTSBackend
from factory.catalog import get_model
from factory.compose import dump_compose_yaml
from factory.controller import Selection
from factory.tui.compose_client import ComposeClient, StackService
from factory.tui.deployment import OWNER, PROJECT, RECIPE, apply, prepare

STT = "kyutai/stt-1b-en_fr-trfs"
TTS = "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice"
TTS_LARGE = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"


def mixed(port=8100):
    return prepare(Selection(stt_id=STT, stt_device="cpu", tts_id=TTS, tts_device="cuda"), port)


@pytest.mark.parametrize("model", [TTS, TTS_LARGE])
def test_qwen_catalog_reports_synthesis_and_correct_model(model):
    spec = get_model(model)
    adapter = Qwen3TTSBackend("http://localhost", model).capabilities().to_dict()
    assert spec.runtime == "vllm-omni" and spec.role == "tts"
    assert spec.capability_id == spec.capabilities["id"]
    assert all(adapter[key] == value for key, value in spec.capabilities.items() if key != "id")
    assert spec.capabilities["provenance"] == {"model": model}


def test_rendered_mixed_compose(monkeypatch, tmp_path):
    try:
        compose = subprocess.run(["docker", "compose", "version"], capture_output=True, timeout=5)
    except FileNotFoundError:
        pytest.skip("Docker Compose unavailable")
    if compose.returncode:
        pytest.skip("Docker Compose unavailable")
    monkeypatch.setenv("VOXSTACK_HF_CACHE", "voxstack-test-cache")
    project = mixed(18100)
    assert project.devices == {"kyutai-stt": "cpu", "qwen3-tts": "cuda"}
    override = tmp_path / "compose.yaml"
    override.write_text(dump_compose_yaml(project.tree))
    base = Path(__file__).resolve().parents[1] / "deploy" / "compose.yaml"
    config = subprocess.run(["docker", "compose", "-p", "voxstack-render-test", "-f", str(base),
                             "-f", str(override), "config", "--format", "json"], check=True,
                            capture_output=True, timeout=10)
    services = json.loads(config.stdout)["services"]
    assert "vllm" not in services and not services["vllm-tts"].get("depends_on")
    assert set(services["api"]["depends_on"]) == {"kyutai-stt", "vllm-tts"}
    port, = services["api"]["ports"]
    assert (port["host_ip"], str(port["published"]), port["target"]) == ("127.0.0.1", "18100", 8100)
    agent_port, = services["agent"]["ports"]
    assert agent_port["host_ip"] == "127.0.0.1"
    bindings = json.loads(services["api"]["environment"]["ENGINE_BINDINGS"])
    assert {entry["model"]: entry["base_url"] for entry in bindings} == {
        STT: "http://kyutai-stt:8022", TTS: "http://vllm-tts:8000",
    }
    kyutai, qwen = services["kyutai-stt"], services["vllm-tts"]
    assert kyutai["environment"]["KYUTAI_DEVICE"] == "cpu"
    assert not kyutai.get("ports") and not kyutai.get("deploy")
    assert qwen["deploy"]["resources"]["reservations"]["devices"][0]["driver"] == "nvidia"
    assert qwen["environment"]["MODEL"] == TTS
    assert qwen["environment"]["ADMIN_RESTORE_LAST_MODEL"] == "false"


def test_prepare_validates_model_and_device():
    with pytest.raises(ValueError, match="CUDA|cuda"):
        prepare(Selection(tts_id=TTS, tts_device="cpu"))
    with pytest.raises(ValueError, match="at least one"):
        prepare(Selection())
    with pytest.raises(ValueError, match="Invalid gateway port"):
        mixed(0)
    with pytest.raises(ValueError, match="GPU to itself"):
        prepare(Selection(stt_id="mistralai/Voxtral-Mini-4B-Realtime-2602", tts_id=TTS_LARGE))
    assert prepare(Selection(stt_id=STT)).expected == {"kyutai-stt": ("stt", STT)}


def test_apply_checks_ownership_recipe_gpu_and_observation(tmp_path):
    client = Mock(spec=ComposeClient, base_file="/repo/deploy/compose.yaml")
    plan = mixed()
    foreign = {"Config": {"Labels": {}}}
    client.inspect.return_value = [foreign]
    with pytest.raises(RuntimeError, match="not owned"):
        apply(client, plan, tmp_path)
    client.compose_up.assert_not_called()
    gpu = {"Id": "gpu", "Name": "/other-gpu", "Config": {"Image": "engines/qwen3-asr"},
           "HostConfig": {"DeviceRequests": [{"Driver": "nvidia"}]}}
    client.inspect.side_effect = [[], [gpu]]
    with pytest.raises(RuntimeError, match="other-gpu"):
        apply(client, plan, tmp_path)
    client.compose_up.assert_not_called()

    client.inspect.side_effect = None
    client.inspect.return_value = []
    with pytest.raises(RuntimeError, match="not detected"):
        client.list_stack.return_value = []
        apply(client, plan, tmp_path)
    target = client.compose_up.call_args.args[0]
    assert target.target == f"{PROJECT}/api"
    assert target.config_files == (client.base_file, str(tmp_path / "compose.yaml"))
    text = Path(target.config_files[1]).read_text()
    labels = {key: next(line.partition(": ")[2] for line in text.splitlines() if key in line)
              for key in (OWNER, RECIPE)}
    assert all(labels.values())

    client.inspect.side_effect = [[{"Id": "own", "Config": {"Labels": labels}}], []]
    gateway = StackService("api", PROJECT, target.config_files, "running", "api-1", "api-id")
    client.list_stack.return_value = [gateway]
    client.gateway_status.return_value = {"ready": {"status": "ready"}, "inventory": {
        "managed": True, "data": [
            {"id": name, "role": role, "model": model, "status": "ready"}
            for name, (role, model) in plan.expected.items()],
    }}
    apply(client, plan, tmp_path)
    client.gateway_status.assert_called_once_with(gateway)
    client.gateway_status.return_value["inventory"]["data"][0]["model"] = "wrong"
    client.inspect.side_effect = None
    with pytest.raises(RuntimeError, match="selected models ready"):
        apply(client, plan, tmp_path)
    client.inspect.return_value = [{"Config": {"Labels": labels}}]
    with pytest.raises(RuntimeError, match="Selection changed"):
        apply(client, mixed(18100), tmp_path)
    with pytest.raises(ValueError, match="Invalid Compose project"):
        apply(client, plan, tmp_path, project="Not valid")
