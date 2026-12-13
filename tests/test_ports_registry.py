"""Ports registry consistency: engines/ports.py is the single source of truth.

Every host/container port in Dockerfiles, server defaults, compose
mappings, the nightly matrix and the docs graphics must match the registry.
Add the row in engines/ports.py first; this test tells you everywhere else
that needs the same number.
"""

from __future__ import annotations

import re
from pathlib import Path

from engines.ports import ENGINE_FAMILIES, PORTS

ROOT = Path(__file__).resolve().parent.parent

DOCKERFILE_FAMILY = {
    "engines/faster-whisper/Dockerfile": "faster-whisper",
    "engines/pocket-tts/Dockerfile": "pocket-tts",
    "engines/granite-turboctc/Dockerfile": "granite-turboctc",
    "engines/qwen3-asr/Dockerfile": "qwen3-asr",
    "engines/nemotron-streaming/Dockerfile": "nemotron-streaming",
    "engines/kyutai-stt/Dockerfile": "kyutai-stt",
    "engines/libra-tts/Dockerfile": "libra-tts",
    "engines/cohere-transcribe/Dockerfile": "cohere-transcribe",
}

MATRIX_ENGINE_FAMILY = {
    "faster-whisper": "faster-whisper",
    "pocket-tts": "pocket-tts",
    "cohere-transcribe": "cohere-transcribe",
    "qwen3-tts": "vllm-tts",
}

def test_dockerfiles_match_registry() -> None:
    for dockerfile, family in DOCKERFILE_FAMILY.items():
        text = (ROOT / dockerfile).read_text()
        if family == "cohere-transcribe":
            continue  # vLLM base image: port comes from the image, not ENV
        env_ports = set(map(int, re.findall(r"_PORT=(\d+)", text)))
        exposed = set(map(int, re.findall(r"EXPOSE (\d+)", text)))
        want = PORTS[family]["container"]
        assert env_ports == {want}, f"{dockerfile}: ENV ports {env_ports} != {want}"
        assert exposed == {want}, f"{dockerfile}: EXPOSE {exposed} != {want}"


def test_server_defaults_match_registry() -> None:
    servers = {
        "engines/faster-whisper/server.py": "faster-whisper",
        "engines/pocket-tts/server.py": "pocket-tts",
        "engines/granite-turboctc/server.py": "granite-turboctc",
        "engines/qwen3-asr/server.py": "qwen3-asr",
        "engines/nemotron-streaming/server.py": "nemotron-streaming",
        "engines/kyutai-stt/server.py": "kyutai-stt",
        "engines/libra-tts/server.py": "libra-tts",
    }
    for server, family in servers.items():
        text = (ROOT / server).read_text()
        assert "--port" in text, f"{server}: no --port flag"
        env_defaults = re.findall(
            r'os\.environ\.get\("[A-Z_]*PORT[A-Z_]*",\s*"(\d+)"', text
        )
        literal_defaults = re.findall(r"default=(\d+)", text)
        found = set(map(int, env_defaults + literal_defaults))
        assert found == {PORTS[family]["container"]}, (
            f"{server}: port default {found} != registry {PORTS[family]['container']}"
        )


PUBLISHED_SERVICE_FAMILY = {
    # Services allowed a host port in the base compose file. Engines are
    # reachable over the compose network by name; local dev binds them via
    # deploy/compose.dev.yaml instead.
    "api": "gateway",
    "agent": "agent",
    "admin": "admin",
}


def test_compose_matches_registry() -> None:
    text = (ROOT / "deploy/compose.yaml").read_text()
    services = re.split(r"(?m)^  (\w[\w-]*):$", text)
    by_name = dict(zip(services[1::2], services[2::2], strict=True))
    for service in ("vllm", "vllm-tts"):
        block = by_name[service]
        assert not re.search(r"(?m)^\s+-\s*\"?\d+:\d+\"?\s*$", block), (
            f"compose service {service}: engine host bindings belong in "
            "compose.dev.yaml, not the base file"
        )
    for service, family in PUBLISHED_SERVICE_FAMILY.items():
        block = by_name[service]
        mappings = re.findall(r'"(?:\$\{[^}]*\}[\d.]*:)?(\d+):(\d+)"', block)
        assert mappings, f"compose service {service}: no host port mapping"
        for host, container in mappings:
            assert int(host) == PORTS[family]["host"], (
                f"compose {service}: host {host} != registry {PORTS[family]['host']}"
            )
            assert int(container) == PORTS[family]["container"], (
                f"compose {service}: container {container} != registry"
            )


def test_nightly_matches_registry() -> None:
    text = (ROOT / ".github/workflows/nightly-certification.yml").read_text()
    blocks = re.split(r"(?m)^\s+- engine:\s+", text)[1:]
    assert blocks
    for block in blocks:
        name = block.split("\n", 1)[0].strip()
        family = MATRIX_ENGINE_FAMILY[name]
        host = int(re.search(r"(?m)^\s+port:\s*(\d+)", block).group(1))
        container = int(re.search(r"(?m)^\s+container_port:\s*(\d+)", block).group(1))
        assert host == PORTS[family]["host"], f"nightly {name}: host {host}"
        assert container == PORTS[family]["container"], f"nightly {name}: container"


def test_graphics_use_registered_ports() -> None:
    known = {p for entry in PORTS.values() for p in entry.values() if p}
    for svg in [
        "docs/architecture.svg",
        "docs/architecture-engines.svg",
        "docs/architecture-factory.svg",
        "docs/architecture-runtime.svg",
    ]:
        text = (ROOT / svg).read_text()
        for port in sorted(set(map(int, re.findall(r":(\d{4})\b", text)))):
            assert port in known, f"{svg}: :{port} is not in engines/ports.py"


def test_gateway_mirror_matches_registry() -> None:
    from app.config import ENGINE_PORT_DEFAULTS

    for family in ENGINE_FAMILIES:
        assert ENGINE_PORT_DEFAULTS[family] == PORTS[family]["host"], (
            f"gateway default for {family} != registry"
        )
