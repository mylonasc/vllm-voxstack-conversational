"""Compose-stack inspection and control (TUI backend): stdlib-only.

Wraps the ``docker`` CLI via an injectable runner (same style as
``factory.services.docker``): every method never raises, returning plain
data or ``{"ok": False, "error": ...}`` dicts instead.

Two responsibilities:

* *Discovery* — which of the known stack services
  (``vllm``, ``vllm-tts``, ``api``, ``admin``, ``agent``) are running, in
  any compose project. Discovery reads ``docker ps`` and matches the
  stack images (``voxstack-*:local``), then resolves project + config
  files from ``docker inspect`` labels, so no project name is assumed.
* *Control* — ``stop`` / ``start`` / ``restart`` / ``up`` / ``down`` /
  ``logs`` through ``docker compose -p <project> -f <files...>`` (or
  plain ``docker logs`` for log tails, which needs no project).
"""

from __future__ import annotations

import json
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

Runner = object  # callable[[Sequence[str]], CompletedProcess-like]; typed loosely on use


STACK_SERVICES = ("vllm", "vllm-tts", "api", "admin", "agent")

STACK_IMAGES = (
    "voxstack-vllm:local",
    "voxstack-api:local",
    "voxstack-admin:local",
    "voxstack-agent:local",
)

_DEFAULT_PROJECT = "voxstack-local"


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent.parent


def _default_files() -> list[str]:
    return [str(_repo_root() / "deploy" / "compose.yaml")]


def _default_runner(cmd: Sequence[str]):  # type: ignore[no-untyped-def]
    return subprocess.run(list(cmd), check=True, capture_output=True, text=True)


@dataclass(frozen=True)
class StackService:
    """One known stack service and the container backing it (if any)."""

    service: str
    container: str | None
    project: str | None
    image: str | None
    state: str  # "running" | "exited" | ... | "missing"
    status: str
    health: str  # "healthy" | "unhealthy" | "starting" | "unknown"
    config_files: tuple[str, ...] = field(default_factory=tuple)


def _parse_ps_line(line: str) -> dict | None:
    try:
        payload = json.loads(line)
    except ValueError:
        return None
    if not isinstance(payload, dict):
        return None
    return payload


def _is_candidate_image(image: str, extra: tuple[str, ...]) -> bool:
    if image in STACK_IMAGES:
        return True
    if not extra:
        return False
    repo = image.split(":")[0]
    return repo.startswith("voxstack-") or repo in {f"engines/{s}" for s in extra}


def _health_from_status(status: str) -> str:
    text = str(status or "")
    if "(healthy)" in text:
        return "healthy"
    if "(unhealthy)" in text:
        return "unhealthy"
    if "(health: starting)" in text or "health: starting" in text:
        return "starting"
    return "unknown"


class ComposeClient:
    """Inspect and control the compose stack; never raises."""

    def __init__(self, runner=None, repo_root: str | Path | None = None,
                 extra_services: Sequence[str] | None = None) -> None:  # type: ignore[no-untyped-def]
        self._runner = runner if runner is not None else _default_runner
        self._repo_root = Path(repo_root) if repo_root is not None else _repo_root()
        # Custom-harness families are also stack citizens when compose
        # manages them (<project>-<family>-1 containers from override
        # files); they appear only when detected, never as missing rows.
        self._extra = tuple(extra_services or ())

    # -- discovery ------------------------------------------------------
    def _run(self, cmd: list[str]):  # type: ignore[no-untyped-def]
        try:
            result = self._runner(cmd)
        except FileNotFoundError as exc:
            raise RuntimeError(f"docker not found: {exc}") from exc
        except Exception as exc:
            raise RuntimeError(str(exc)) from exc
        if getattr(result, "returncode", 0) not in (0, None):
            detail = str(
                getattr(result, "stderr", "") or getattr(result, "stdout", "")
            ).strip()
            raise RuntimeError(detail or "docker command failed")
        return result

    def list_stack(self) -> list[StackService]:
        """Return one row per known stack service; ``[]`` when docker is down."""
        try:
            result = self._run(["docker", "ps", "--format", "json"])
        except Exception:
            return [self._missing(service) for service in STACK_SERVICES]
        candidates: dict[str, dict] = {}
        for raw in str(getattr(result, "stdout", "") or "").splitlines():
            entry = _parse_ps_line(raw)
            if entry is None:
                continue
            image = str(entry.get("Image") or "")
            if not _is_candidate_image(image, self._extra):
                continue
            names = entry.get("Names") or entry.get("Name") or ""
            name = str(names).split(",")[0].strip()
            if name:
                candidates[name] = entry
        if not candidates:
            return [self._missing(service) for service in STACK_SERVICES]
        try:
            inspected = self._run(["docker", "inspect", *sorted(candidates)])
            items = json.loads(str(getattr(inspected, "stdout", "") or "[]"))
        except Exception:
            items = []
        by_name = {str(i.get("Name", "")).lstrip("/"): i for i in items if isinstance(i, dict)}
        rows: list[StackService] = []
        seen: set[str] = set()
        for name, item in by_name.items():
            labels = item.get("Config", {}).get("Labels") or {}
            if not isinstance(labels, dict):
                labels = {}
            service = str(labels.get("com.docker.compose.service") or "")
            if service not in STACK_SERVICES and service not in self._extra:
                continue
            seen.add(service)
            state = item.get("State", {}) or {}
            health = (state.get("Health") or {}).get("Status") or ""
            files = str(labels.get("com.docker.compose.project.config_files") or "")
            rows.append(
                StackService(
                    service=service,
                    container=name,
                    project=str(labels.get("com.docker.compose.project") or "") or None,
                    image=str(item.get("Config", {}).get("Image") or "") or None,
                    state=str(state.get("Status") or "unknown"),
                    status=f"{state.get('Status') or '?'} ({name})",
                    health=str(health or _health_from_status(
                        str(candidates.get(name, {}).get("Status") or ""))),
                    config_files=tuple(f for f in files.split(",") if f),
                )
            )
        for service in STACK_SERVICES:
            if service not in seen:
                rows.append(self._missing(service))
        order = {name: index for index, name in enumerate(STACK_SERVICES)}
        rows.sort(key=lambda row: order.get(row.service, 99))
        return rows

    @staticmethod
    def _missing(service: str) -> StackService:
        return StackService(
            service=service, container=None, project=None, image=None,
            state="missing", status="not running", health="unknown",
        )

    # -- control --------------------------------------------------------
    def _compose_base(
        self, service: str | None = None,
        extra_files: Sequence[str] | None = None,
    ) -> list[str] | dict:
        """Resolve ``docker compose -p <project> -f ...`` prefix for *service*.

        Prefers the project/files of a detected container; falls back to
        the repo's base file with the default project name.
        """
        files: list[str] = list(extra_files or [])
        project: str | None = None
        if service is not None:
            for row in self.list_stack():
                if row.service == service and row.container:
                    project = row.project or project
                    for path in row.config_files:
                        if path not in files:
                            files.append(path)
                    break
        if not files:
            files = [str(self._repo_root / "deploy" / "compose.yaml")]
        if project is None:
            project = _DEFAULT_PROJECT
        return ["docker", "compose", "-p", project, *[
            part for path in files for part in ("-f", path)
        ]]

    def service_op(
        self, service: str, op: str,
        extra_files: Sequence[str] | None = None,
    ) -> dict:
        """Run ``stop`` / ``start`` / ``restart`` for one stack service."""
        if service not in STACK_SERVICES and service not in self._extra:
            return {"ok": False, "service": service, "op": op,
                    "error": f"unknown stack service {service!r}"}
        if op not in ("stop", "start", "restart"):
            return {"ok": False, "service": service, "op": op,
                    "error": f"unknown op {op!r}"}
        try:
            base = self._compose_base(service, extra_files)
            assert isinstance(base, list)
            self._run([*base, op, service])
        except Exception as exc:
            return {"ok": False, "service": service, "op": op, "error": str(exc)}
        return {"ok": True, "service": service, "op": op}

    def up(
        self, services: Sequence[str] | None = None,
        extra_files: Sequence[str] | None = None,
        build: bool = False,
    ) -> dict:
        """``docker compose up -d`` for *services* (all stack when omitted)."""
        names = [s for s in (services or []) if s in STACK_SERVICES]
        try:
            base = self._compose_base(names[0] if names else None, extra_files)
            assert isinstance(base, list)
            cmd = [*base, "up", "-d"]
            if build:
                cmd.append("--build")
            cmd.extend(names)
            self._run(cmd)
        except Exception as exc:
            return {"ok": False, "op": "up", "error": str(exc)}
        return {"ok": True, "op": "up", "services": names or list(STACK_SERVICES)}

    def down(self, extra_files: Sequence[str] | None = None) -> dict:
        """``docker compose down`` (removes stack containers)."""
        try:
            base = self._compose_base(None, extra_files)
            assert isinstance(base, list)
            self._run([*base, "down"])
        except Exception as exc:
            return {"ok": False, "op": "down", "error": str(exc)}
        return {"ok": True, "op": "down"}

    def logs(self, service: str, tail: int = 200) -> str:
        """Return ``docker logs --tail N`` for the service container."""
        try:
            count = max(1, int(tail))
        except (TypeError, ValueError):
            count = 200
        if service not in STACK_SERVICES:
            return ""
        container: str | None = None
        for row in self.list_stack():
            if row.service == service and row.container:
                container = row.container
                break
        if container is None:
            return ""
        try:
            result = self._run(["docker", "logs", "--tail", str(count), container])
        except Exception:
            return ""
        try:
            return str(getattr(result, "stdout", "") or "")
        except Exception:
            return ""


__all__ = [
    "STACK_SERVICES",
    "STACK_IMAGES",
    "StackService",
    "ComposeClient",
]
