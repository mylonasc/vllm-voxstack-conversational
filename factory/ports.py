"""Effective ports (top-level configurable).

Canonical host/container ports live in ``engines/ports.py`` (single source
of truth; enforced by ``tests/test_ports_registry.py``). The *host* side can
be overridden per family without touching images through::

    VOXSTACK_PORT_<FAMILY>=<port>   # e.g. VOXSTACK_PORT_GRANITE_TURBOCTC=8022

The container side is never overridden: images listen on their canonical
container port, so ``-p <host>:<container>`` remapping is always safe.
``factory.catalog`` keeps the canonical values; the effective host port is
applied in ``factory.services.descriptor`` (URLs, ``docker run -p``),
``factory.compose`` and ``factory.ports.engine_url``. The gateway already
accepts the same remap via ``ENGINE_BASE_URLS`` (see ``app/config.py``).
"""

from __future__ import annotations

import os

# Serving families whose canonical ports live under a different registry key.
PORT_KEY_ALIASES: dict[str, str] = {
    "voxtral": "vllm-stt",
    "qwen3-tts": "vllm-tts",
}

ENV_PREFIX = "VOXSTACK_PORT_"


def port_key(family: str) -> str:
    """Registry key holding the canonical ports for a serving family."""
    return PORT_KEY_ALIASES.get(family, family)


def env_name(family: str) -> str:
    """Top-level override variable for a serving family."""
    return ENV_PREFIX + family.upper().replace("-", "_")


def _registry() -> dict:
    from engines.ports import PORTS  # type: ignore[import]

    return PORTS


def canonical_host_port(family: str) -> int | None:
    """Canonical host port from the registry (never overridden here)."""
    return _registry().get(port_key(family), {}).get("host")


def canonical_container_port(family: str) -> int | None:
    """Canonical container port (images listen here; never overridden)."""
    return _registry().get(port_key(family), {}).get("container")


def host_port(family: str) -> int | None:
    """Effective host port: ``VOXSTACK_PORT_<FAMILY>`` wins, else canonical.

    Raises :class:`ValueError` on a non-numeric or out-of-range override so
    typos fail fast instead of binding the wrong port.
    """
    raw = os.environ.get(env_name(family), "").strip()
    if not raw:
        return canonical_host_port(family)
    try:
        port = int(raw)
    except ValueError:
        raise ValueError(f"{env_name(family)}={raw!r} is not a port number") from None
    if not 1 <= port <= 65535:
        raise ValueError(f"{env_name(family)}={raw!r} is out of range 1-65535")
    return port


def engine_url(family: str, host: str = "127.0.0.1") -> str | None:
    """Base URL for a family on its effective host port (None when portless)."""
    port = host_port(family)
    if port is None:
        return None
    return f"http://{host}:{port}"


__all__ = [
    "PORT_KEY_ALIASES",
    "canonical_container_port",
    "canonical_host_port",
    "engine_url",
    "env_name",
    "host_port",
    "port_key",
]
