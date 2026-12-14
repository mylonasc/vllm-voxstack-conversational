"""Discover this checkout's Compose services and act on the selected target."""

from __future__ import annotations

import json
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

from ..services.docker import uses_gpu
from ..switch import PROBE, PROBE_HTTP

STACK_SERVICES = ("vllm", "vllm-tts", "api", "admin", "agent")
_DEFAULT_PROJECT = "voxstack-local"
_LABEL = "com.docker.compose."
MANAGED_LABEL = "org.voxstack.tui-owner"
_INVENTORY = PROBE_HTTP + """
from app.config import get_settings
from app.engine_inventory import bindings
inventory = get('/engines')
hosts = {binding.id: binding.base_url.host for binding in bindings(get_settings())}
print(json.dumps({'inventory': inventory, 'hosts': hosts}))
"""
_SUPERVISOR_LOGS = """
import json, os, sys, urllib.request
key = os.getenv('SUPERVISOR_API_KEY')
headers = {'Authorization': 'Bearer ' + key} if key else {}
req = urllib.request.Request('http://127.0.0.1:8001/logs?lines=' + sys.argv[1], headers=headers)
with urllib.request.urlopen(req, timeout=5) as response:
    print('\\n'.join(json.load(response)['lines']))
"""
_ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")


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
    image: str = ""
    device: str = "cpu"
    model: str | None = None
    managed: bool = False

    @property
    def target(self) -> str:
        return f"{self.project}/{self.service}"


def _default_runner(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    timeout = 1800 if cmd[1] == "compose" else 120 if cmd[1] in {"stop", "restart"} else 20
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


class ComposeClient:
    def __init__(self, runner=None, repo_root=None, extra_services=()) -> None:
        self._runner = runner if runner is not None else _default_runner
        root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parents[2]
        self._base_file = str((root / "deploy" / "compose.yaml").resolve())
        self._services = (*STACK_SERVICES, *(extra_services or ()))

    @property
    def base_file(self) -> str:
        return self._base_file

    def _run(self, cmd: list[str]) -> subprocess.CompletedProcess[str]:
        result = self._runner(cmd)
        if result.returncode:
            raise RuntimeError(result.stderr.strip() or result.stdout.strip() or "Docker failed")
        return result

    def list_stack(self) -> list[StackService]:
        """Include stopped services; errors propagate so unknown isn't shown as down."""
        items = self.inspect(["--filter", f"label={_LABEL}project"])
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
            config = item.get("Config") or {}
            # Inspect contains credentials; retain only the explicitly needed setting.
            model = next((v[6:] for v in config.get("Env") or () if v.startswith("MODEL=")), None)
            rows.append(StackService(
                service=service, project=project, config_files=files,
                state=state.get("Status") or "unknown",
                container=item["Name"].lstrip("/"), container_id=item["Id"],
                health=(state.get("Health") or {}).get("Status", "unknown"),
                env_files=self._label_paths(labels, "environment_file", working_dir),
                working_dir=working_dir,
                image=config.get("Image", ""), device="cuda" if uses_gpu(item.get("HostConfig") or {}) else "cpu",
                model=model,
                managed=MANAGED_LABEL in labels,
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
                if source.managed and service in {"vllm", "vllm-tts"}:
                    continue  # Config selects the residents in managed projects.
                if (project, service) not in present:
                    rows.append(StackService(
                        service, project, source.config_files,
                        env_files=source.env_files, working_dir=source.working_dir,
                        managed=source.managed,
                    ))
        return sorted(rows, key=lambda r: (r.project, self._services.index(r.service), r.container or ""))

    def inspect(self, filters: list[str], *, all_containers: bool = True) -> list[dict]:
        ids = self._run(["docker", "ps", "-aq" if all_containers else "-q", *filters]).stdout.split()
        return json.loads(self._run(["docker", "container", "inspect", *ids]).stdout) if ids else []

    def gateway_status(self, row: StackService, *, inventory_only: bool = False) -> dict:
        if not row.container_id or row.state != "running":
            return {}
        # Query through the gateway container; engine ports and API keys need not be exposed.
        return json.loads(self._run([
            "docker", "exec", row.container_id, "python3", "-c", _INVENTORY if inventory_only else PROBE,
        ]).stdout)

    def compose_up(self, row: StackService) -> None:
        self._run([*self._compose(row), "up", "-d", "--wait", "--wait-timeout", "900", row.service])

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
        text = result.stdout + result.stderr
        if row.state == "running" and row.service in {"vllm", "vllm-tts"}:
            try:
                engine = self._run(["docker", "exec", row.container_id, "python3", "-c",
                                    _SUPERVISOR_LOGS, str(tail)]).stdout
                text += "\n--- vLLM model logs ---\n" + engine
            except (OSError, RuntimeError, subprocess.SubprocessError):
                text += "\n<supervisor model logs unavailable>"
        return _ANSI.sub("", text)
