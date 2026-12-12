"""Effective ports: canonical registry + VOXSTACK_PORT_<FAMILY> overrides."""

from __future__ import annotations

import pytest

from engines.ports import PORTS
from factory import ports
from factory.ports import (
    canonical_container_port,
    canonical_host_port,
    engine_url,
    env_name,
    host_port,
    port_key,
)


def test_aliases_and_env_names() -> None:
    assert port_key("voxtral") == "vllm-stt"
    assert port_key("qwen3-tts") == "vllm-tts"
    assert port_key("granite-turboctc") == "granite-turboctc"
    assert env_name("granite-turboctc") == "VOXSTACK_PORT_GRANITE_TURBOCTC"


def test_defaults_match_registry(monkeypatch) -> None:
    for fam in (
        "voxtral",
        "qwen3-tts",
        "faster-whisper",
        "granite-turboctc",
        "cohere-transcribe",
    ):
        monkeypatch.delenv(env_name(fam), raising=False)
    assert host_port("granite-turboctc") == PORTS["granite-turboctc"]["host"] == 8007
    assert host_port("voxtral") == PORTS["vllm-stt"]["host"]
    assert canonical_host_port("qwen3-tts") == PORTS["vllm-tts"]["host"]
    assert canonical_container_port("granite-turboctc") == 8007
    assert engine_url("faster-whisper") == "http://127.0.0.1:8019"


def test_override_remaps_host_only(monkeypatch) -> None:
    monkeypatch.setenv("VOXSTACK_PORT_GRANITE_TURBOCTC", "8022")
    assert host_port("granite-turboctc") == 8022
    assert canonical_host_port("granite-turboctc") == 8007
    assert canonical_container_port("granite-turboctc") == 8007
    assert engine_url("granite-turboctc") == "http://127.0.0.1:8022"


def test_bad_override_fails_fast(monkeypatch) -> None:
    monkeypatch.setenv("VOXSTACK_PORT_GRANITE_TURBOCTC", "notaport")
    with pytest.raises(ValueError):
        host_port("granite-turboctc")
    monkeypatch.setenv("VOXSTACK_PORT_GRANITE_TURBOCTC", "99999")
    with pytest.raises(ValueError):
        host_port("granite-turboctc")


def test_descriptor_uses_effective_port(monkeypatch) -> None:
    from factory.services import describe_family

    monkeypatch.setenv("VOXSTACK_PORT_GRANITE_TURBOCTC", "8022")
    desc = describe_family("granite-turboctc")
    assert desc is not None
    assert desc.host_port == 8022
    assert desc.container_port == 8007
    assert desc.health_url == "http://127.0.0.1:8022/health"
    monkeypatch.delenv("VOXSTACK_PORT_GRANITE_TURBOCTC")
    assert ports.host_port("granite-turboctc") == 8007
