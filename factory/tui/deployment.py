"""Apply a factory selection to a dedicated, TUI-owned Compose project."""

from __future__ import annotations

import hashlib
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

from ..catalog import get_model
from ..compose import ReplaceList, build_override, dump_compose_yaml
from ..controller import Selection, validate
from ..launch import resolve_device
from ..services.docker import uses_gpu
from ..switch import observation_matches
from .compose_client import MANAGED_LABEL, ComposeClient, StackService

PROJECT = "voxstack-tui"
OWNER = MANAGED_LABEL
RECIPE = "org.voxstack.tui-recipe"


@dataclass(frozen=True)
class Deployment:
    tree: dict
    expected: dict[str, tuple[str, str]]
    cuda: bool
    devices: dict[str, str]
    port: int


def prepare(selection: Selection, port: int = 8100) -> Deployment:
    errors = validate(selection)
    if errors:
        raise ValueError("; ".join(e["message"] for e in errors))
    specs = [(get_model(mid), device) for mid, device in (
        (selection.stt_id, selection.stt_device), (selection.tts_id, selection.tts_device),
    ) if mid]
    if not specs or any(not s or not s.serving or not s.gateway_compatible for s, _ in specs):
        raise ValueError("Select at least one gateway-compatible local speech model")
    if not 1 <= port <= 65535:
        raise ValueError("Invalid gateway port")
    gpu_specs = [s for s, device in specs if resolve_device(s, device) == "cuda"]
    if len(gpu_specs) > 1 and any("1.7B" in s.id and s.family == "qwen3-tts" for s in gpu_specs):
        raise ValueError("Qwen3-TTS 1.7B needs the GPU to itself on this stack")
    tree = build_override(selection)
    services = tree["services"]
    services["api"]["ports"] = ReplaceList([f"127.0.0.1:{port}:8100"])
    services["agent"] = {"ports": ReplaceList(["127.0.0.1:8103:8103"]),
                         "environment": {"OPENAI_MODEL": selection.llm_model or "gpt-4o"}}
    # Use Compose DNS; do not reserve the standalone harness's host port.
    for spec, _ in specs:
        if spec.runtime == "custom-harness":
            services[spec.family].pop("ports", None)
            services[spec.family]["healthcheck"].update({"start_period": "10m", "interval": "10s"})
    expected = {spec.family: (spec.role, spec.id) for spec, _ in specs}
    devices = {spec.family: resolve_device(spec, device) for spec, device in specs}
    return Deployment(tree, expected, bool(gpu_specs), devices, port)


def apply(client: ComposeClient, deployment: Deployment, directory: Path, *,
          project: str = PROJECT) -> None:
    """Start the selected gateway and dependencies, never adopting an existing project."""
    from fcntl import LOCK_EX, LOCK_NB, flock

    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,47}", project):
        raise ValueError("Invalid Compose project name")
    directory = directory.resolve()
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (directory / "deploy.lock").open("a") as lock:
        flock(lock, LOCK_EX | LOCK_NB)
        _apply_locked(client, deployment, directory, project)


def _apply_locked(client: ComposeClient, deployment: Deployment, directory: Path, project: str) -> None:
    owner = hashlib.sha256(f"{directory}:{client.base_file}".encode()).hexdigest()
    data = dump_compose_yaml(deployment.tree)
    recipe = hashlib.sha256(data.encode()).hexdigest()
    owned = client.inspect(["--filter", f"label=com.docker.compose.project={project}"])
    for item in owned:
        labels = item["Config"].get("Labels") or {}
        if labels.get(OWNER) != owner:
            raise RuntimeError(f"Project {project} is not owned by this TUI configuration")
        if labels.get(RECIPE) != recipe:
            raise RuntimeError(f"Selection changed: use Stack → D on {project}, then apply again")
    if deployment.cuda:
        own_ids = {item["Id"] for item in owned}
        conflicts = [item["Name"].lstrip("/") for item in client.inspect([], all_containers=False)
                     if item["Id"] not in own_ids and uses_gpu(item.get("HostConfig") or {})
                     and item.get("Config", {}).get("Image", "").startswith(("voxstack-", "engines/"))]
        if conflicts:
            raise RuntimeError(f"Stop other VoxStack GPU containers first: {', '.join(conflicts)}")
    path = directory / "compose.yaml"
    services = {name: {**cfg, "labels": {**cfg.get("labels", {}), OWNER: owner, RECIPE: recipe}}
                for name, cfg in deployment.tree["services"].items()}
    services.setdefault("admin", {})["labels"] = {OWNER: owner, RECIPE: recipe}
    temp = path.with_suffix(".tmp")
    temp.write_text(dump_compose_yaml({**deployment.tree, "services": services}), encoding="utf-8")
    temp.replace(path)
    deploy_dir = Path(client.base_file).parent
    env_file = deploy_dir / ".env"
    target = StackService("api", project, (client.base_file, str(path)),
                          working_dir=str(deploy_dir), env_files=(str(env_file),) if env_file.is_file() else ())
    try:
        client.compose_up(target)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"Compose startup timed out; check Stack logs for {project}") from exc
    gateway = next((row for row in client.list_stack() if row.project == project
                    and row.service == "api" and row.container_id), None)
    if gateway is None:
        raise RuntimeError("Gateway container not detected after startup")
    snapshot = client.gateway_status(gateway)
    if not observation_matches(snapshot, deployment.expected):
        raise RuntimeError("Gateway did not report the selected models ready; inspect Stack logs")
