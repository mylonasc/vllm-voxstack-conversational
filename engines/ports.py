"""Single source of truth for every port in the stack (host and container).

Everything else — Dockerfiles, server argparse defaults, compose mappings,
the nightly matrix, the docs graphics — mirrors this file, enforced by
tests/test_ports_registry.py. Add a row here first, then wire the rest.

Conventions:
- Public surface (host-bound): gateway, agent, admin, static demos.
- ``vllm-*`` services talk over the compose network; only the gateway and
  the agent are reachable from a browser.
- Custom engines listen on their canonical port *inside* their image too,
  so ``docker run -p <host>:<host>`` is a 1:1 mapping and local dev needs
  no translation table.
- ``:8005`` belonged to two engines; Cohere moved to ``:8021``.
"""

from __future__ import annotations

PORTS: dict[str, dict[str, int | None]] = {
    # Public surface.
    "gateway": {"host": 8100, "container": 8100},
    "agent": {"host": 8103, "container": 8103},
    "admin": {"host": 8101, "container": 8101},
    "demos": {"host": 5173, "container": None},
    # vLLM services (one model per process).
    "vllm-stt": {"host": 8000, "container": 8000},
    "vllm-tts": {"host": 8002, "container": 8000},
    "supervisor": {"host": None, "container": 8001},
    # Custom engine images (harness servers).
    "faster-whisper": {"host": 8019, "container": 8019},
    "pocket-tts": {"host": 8016, "container": 8016},
    "granite-turboctc": {"host": 8007, "container": 8007},
    "qwen3-asr": {"host": 8012, "container": 8012},
    "nemotron-streaming": {"host": 8018, "container": 8018},
    "libra-tts": {"host": 8005, "container": 8005},
    "cohere-transcribe": {"host": 8021, "container": 8000},
    "kyutai-stt": {"host": 8022, "container": 8022},
}

# Gateway-routable engine families (subset of PORTS keys) for /engines/*.
ENGINE_FAMILIES: tuple[str, ...] = (
    "faster-whisper",
    "pocket-tts",
    "granite-turboctc",
    "qwen3-asr",
    "nemotron-streaming",
    "libra-tts",
    "cohere-transcribe",
    "kyutai-stt",
)


def host_port(name: str) -> int | None:
    return PORTS[name].get("host")  # type: ignore[return-value]


def container_port(name: str) -> int | None:
    return PORTS[name].get("container")  # type: ignore[return-value]
