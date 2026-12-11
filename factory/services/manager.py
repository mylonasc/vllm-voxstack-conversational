"""ServiceManager protocol + in-memory fake (S04).

Dict-based signatures so the real docker implementation (S05) can drop in
without changing callers. Stdlib-only.
"""

from __future__ import annotations

from typing import Protocol


class ServiceManager(Protocol):
    """Lifecycle control for one deployable family per method call."""

    def list_services(self) -> list[dict]:
        """Return [{'family': str, 'running': bool, ...}, ...]."""
        ...

    def status(self, family: str) -> dict:
        """Return {'family': str, 'running': bool, ...}."""
        ...

    def start(self, family: str, device: str = "cpu") -> dict:
        """Start a family; return {'family': str, 'running': bool, ...}."""
        ...

    def stop(self, family: str) -> dict:
        """Stop a family; return {'family': str, 'running': bool}."""
        ...

    def logs(self, family: str, tail: int = 100) -> str:
        """Return the last `tail` log lines for a family."""
        ...

    def wait_ready(self, family: str, timeout: float = 30.0) -> bool:
        """Return True when the family is ready before `timeout` seconds."""
        ...


class FakeServiceManager:
    """In-memory ServiceManager for tests and offline planning."""

    def __init__(self) -> None:
        self.started: set[str] = set()
        self._logs: dict[str, list[str]] = {}

    def list_services(self) -> list[dict]:
        return [{"family": fam, "running": True} for fam in sorted(self.started)]

    def status(self, family: str) -> dict:
        return {"family": family, "running": family in self.started}

    def start(self, family: str, device: str = "cpu") -> dict:
        self.started.add(family)
        self._logs.setdefault(family, []).append(f"started device={device}")
        return {"family": family, "running": True, "device": device}

    def stop(self, family: str) -> dict:
        self.started.discard(family)
        self._logs.setdefault(family, []).append("stopped")
        return {"family": family, "running": False}

    def logs(self, family: str, tail: int = 100) -> str:
        return "\n".join(self._logs.get(family, [])[-tail:])

    def wait_ready(self, family: str, timeout: float = 30.0) -> bool:
        _ = timeout
        return family in self.started


__all__ = ["ServiceManager", "FakeServiceManager"]
