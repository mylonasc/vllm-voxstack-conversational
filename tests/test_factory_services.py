"""S04: factory service descriptors + docker args + state + fake manager."""

from __future__ import annotations

from pathlib import Path

import pytest

from engines.ports import ENGINE_FAMILIES, PORTS
from factory.services import (
    FakeServiceManager,
    describe_family,
    docker_run_args,
    list_services,
    load_state,
    save_state,
)
from factory.services.state import DesiredState


def test_descriptors_cover_engine_families() -> None:
    descs = list_services()
    by_family = {d.family: d for d in descs}
    for fam in ENGINE_FAMILIES:
        assert fam in by_family, f"missing descriptor for {fam}"
    # One descriptor per distinct catalog family, sorted.
    assert [d.family for d in descs] == sorted(by_family)
    assert describe_family("no-such-family") is None


def _registry_key(family: str, role_hint: str = "") -> str:
    if family in ("voxtral", "qwen3-tts"):
        return "vllm-tts" if family == "qwen3-tts" else "vllm-stt"
    return family


def test_ports_match_registry_and_urls() -> None:
    for fam in ENGINE_FAMILIES:
        desc = describe_family(fam)
        assert desc is not None
        want = PORTS[fam]
        assert desc.host_port == want["host"], fam
        assert desc.container_port == want["container"], fam
        assert desc.gpu_class in ("resident", "exclusive-gpu", "cpu"), fam
        assert isinstance(desc.concurrency, str) and desc.concurrency, fam
        assert isinstance(desc.env_defaults, dict), fam
        ready_path = "/v1/models" if fam == "cohere-transcribe" else "/ready"
        health_path = ready_path if fam == "cohere-transcribe" else "/health"
        assert desc.health_url == f"http://127.0.0.1:{want['host']}{health_path}", fam
        assert desc.ready_url == f"http://127.0.0.1:{want['host']}{ready_path}", fam
        assert desc.models_url == f"http://127.0.0.1:{want['host']}/v1/models", fam
    # Resident vLLM families resolve through the vllm-stt/vllm-tts port keys.
    voxtral = describe_family("voxtral")
    assert voxtral is not None
    assert voxtral.host_port == PORTS["vllm-stt"]["host"]
    qwen_tts = describe_family("qwen3-tts")
    assert qwen_tts is not None
    assert qwen_tts.host_port == PORTS["vllm-tts"]["host"]


def test_docker_run_args_ports_and_gpus() -> None:
    gpu = describe_family("nemotron-streaming")
    assert gpu is not None
    assert gpu.gpu_class == "exclusive-gpu"
    cpu = describe_family("faster-whisper")
    assert cpu is not None
    assert cpu.gpu_class == "cpu"

    cuda_args = docker_run_args(gpu, device="cuda")
    assert "-p" in cuda_args
    assert f"{gpu.host_port}:{gpu.container_port}" in cuda_args
    assert "--gpus" in cuda_args
    assert cuda_args[cuda_args.index("--gpus") + 1] == "all"
    assert cuda_args[-1] == gpu.image
    assert "--name" in cuda_args
    assert cuda_args[cuda_args.index("--name") + 1] == f"voxstack-{gpu.family}"

    cpu_device_args = docker_run_args(gpu, device="cpu")
    assert "--gpus" not in cpu_device_args

    with pytest.raises(ValueError, match="use cpu"):
        docker_run_args(cpu, device="cuda")

    # env defaults + override + shared cache volume + hub env.
    env_args = docker_run_args(cpu, extra_env={"WHISPER_MODEL_SIZE": "small"})
    assert "-v" in env_args
    assert "voxstack-hf-cache:/cache/huggingface" in env_args
    assert "-e" in env_args
    assert "WHISPER_MODEL_SIZE=small" in env_args
    assert "HF_HOME=/cache/huggingface" in env_args
    assert "HF_HUB_CACHE=/cache/huggingface/hub" in env_args
    assert env_args[-1] == cpu.image

    custom = docker_run_args(
        cpu, name_prefix="test-", extra_env={"A": "1"}, hf_cache="/tmp/hf"
    )
    assert custom[custom.index("--name") + 1] == f"test-{cpu.family}"
    assert "/tmp/hf:/cache/huggingface" in custom


def test_state_roundtrip_tmp_path(tmp_path: Path) -> None:
    path = tmp_path / "desired.json"
    state = DesiredState(
        stt_id="ibm-granite/granite-speech-5.0-470m-turboctc",
        tts_id="kyutai/pocket-tts",
        llm_model="Qwen/Qwen2.5-0.5B",
        devices={"stt": "cuda", "tts": "cpu"},
    )
    save_state(path, state)
    loaded = load_state(path)
    assert loaded == state
    # Missing and corrupt files yield an empty state instead of raising.
    assert load_state(tmp_path / "missing.json") == DesiredState()
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    assert load_state(bad) == DesiredState()


def test_fake_manager_start_stop_status() -> None:
    mgr = FakeServiceManager()
    assert mgr.status("faster-whisper")["running"] is False
    assert mgr.wait_ready("faster-whisper") is False
    started = mgr.start("faster-whisper", device="cpu")
    assert started["running"] is True
    assert mgr.status("faster-whisper")["running"] is True
    assert mgr.wait_ready("faster-whisper") is True
    assert any(s["family"] == "faster-whisper" for s in mgr.list_services())
    assert isinstance(mgr.logs("faster-whisper"), str)
    stopped = mgr.stop("faster-whisper")
    assert stopped["running"] is False
    assert mgr.status("faster-whisper")["running"] is False
    assert mgr.wait_ready("faster-whisper") is False
