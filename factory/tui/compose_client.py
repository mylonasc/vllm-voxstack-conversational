"""Discover this checkout's Compose services and act on the selected target."""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

STACK_SERVICES = ("vllm", "vllm-tts", "api", "admin", "agent")
_DEFAULT_PROJECT = "voxstack-local"
_LABEL = "com.docker.compose."


@dataclass(frozen=True)
class StackService:
    service: str
    project: str
    config_files: tuple[str, ...]
    state: str = "missing"
    container: str | None = None
    container_id: str | None = None
    health: str = "unknown"
    env_files: tuple[str, ...] = ()
    working_dir: str | None = None

    @property
    def target(self) -> str:
        return f"{self.project}/{self.service}"


def _default_runner(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    timeout = 600 if cmd[1] in {"compose", "stop", "restart"} else 10
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


class ComposeClient:
    def __init__(self, runner=None, repo_root=None, extra_services=()) -> None:
        self._runner = runner if runner is not None else _default_runner
        root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parents[2]
        self._base_file = str((root / "deploy" / "compose.yaml").resolve())
        self._services = (*STACK_SERVICES, *(extra_services or ()))

    def _run(self, cmd: list[str]) -> subprocess.CompletedProcess[str]:
        result = self._runner(cmd)
        if result.returncode:
            raise RuntimeError(result.stderr.strip() or result.stdout.strip() or "Docker failed")
        return result

    def list_stack(self) -> list[StackService]:
        """Include stopped services; errors propagate so unknown isn't shown as down."""
        ids = self._run([
            "docker", "ps", "-aq", "--filter", f"label={_LABEL}project",
        ]).stdout.split()
        items = json.loads(self._run(["docker", "container", "inspect", *ids]).stdout) if ids else []
        rows: list[StackService] = []
        for item in items:
            labels = item.get("Config", {}).get("Labels") or {}
            service = labels.get(_LABEL + "service")
            project = labels.get(_LABEL + "project")
            if service not in self._services or not project:
                continue
            if labels.get(_LABEL + "oneoff", "false").lower() == "true":
                continue
            working_dir = labels.get(_LABEL + "project.working_dir")
            files = self._label_paths(labels, "config_files", working_dir)
            if not files or files[0] != self._base_file:
                continue
            state = item.get("State") or {}
            rows.append(StackService(
                service=service, project=project, config_files=files,
                state=state.get("Status") or "unknown",
                container=item["Name"].lstrip("/"), container_id=item["Id"],
                health=(state.get("Health") or {}).get("Status", "unknown"),
                env_files=self._label_paths(labels, "environment_file", working_dir),
                working_dir=working_dir,
            ))
        if not rows:
            if any((item.get("Config", {}).get("Labels") or {}).get(_LABEL + "project")
                   == _DEFAULT_PROJECT for item in items):
                raise RuntimeError(f"Project name {_DEFAULT_PROJECT!r} is already in use")
            return [StackService(service, _DEFAULT_PROJECT, (self._base_file,))
                    for service in STACK_SERVICES]
        projects = {row.project: row for row in rows}
        present = {(row.project, row.service) for row in rows}
        for project, source in projects.items():
            for service in STACK_SERVICES:
                if (project, service) not in present:
                    rows.append(StackService(
                        service, project, source.config_files,
                        env_files=source.env_files, working_dir=source.working_dir,
                    ))
        return sorted(rows, key=lambda r: (r.project, self._services.index(r.service), r.container or ""))

    @staticmethod
    def _label_paths(labels: dict, key: str, working_dir: str | None) -> tuple[str, ...]:
        return tuple(str((Path(working_dir or ".") / path).resolve())
                     for path in labels.get(_LABEL + "project." + key, "").split(",") if path)

    def _compose(self, row: StackService) -> list[str]:
        if not row.config_files or row.config_files[0] != self._base_file:
            raise ValueError("Not a Compose project from this checkout")
        args = ["docker", "compose", "-p", row.project]
        if row.working_dir:
            args += ["--project-directory", row.working_dir]
        for path in row.env_files:
            args += ["--env-file", path]
        for path in row.config_files:
            args += ["-f", path]
        return args

    def service_op(self, row: StackService, op: str) -> dict:
        """Use the exact container ID for existing rows, not the service name."""
        try:
            if row.service not in self._services:
                raise ValueError(f"Unknown service {row.service!r}")
            if op not in {"up", "stop", "restart"}:
                raise ValueError(f"Unknown operation {op!r}")
            if row.container_id:
                self._run(["docker", "start" if op == "up" else op, "--", row.container_id])
            elif op == "up":
                # Recheck a missing row before creating it: a refresh is not a lock
                # on the daemon, and another operator may have created the project.
                if row not in self.list_stack():
                    raise ValueError("Compose selection changed; refresh first")
                self._run([*self._compose(row), "up", "-d", row.service])
            else:
                raise ValueError("No container for this service")
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
            return {"ok": False, "error": str(exc)}
        return {"ok": True}

    def down(self, row: StackService) -> dict:
        """Tear down only the selected, still-discoverable Compose project."""
        try:
            if not any(r.container_id and r.project == row.project
                       and r.config_files == row.config_files for r in self.list_stack()):
                raise ValueError("Compose project no longer detected; refresh first")
            self._run([*self._compose(row), "down"])
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
            return {"ok": False, "error": str(exc)}
        return {"ok": True}

    def logs(self, row: StackService, tail: int = 200) -> str:
        if not row.container_id:
            return "No container for this service"
        result = self._run(["docker", "logs", "--tail", str(tail), "--", row.container_id])
        return result.stdout + result.stderr
