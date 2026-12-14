"""Opt-in CPU-only Compose transitions for explicitly owned projects."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any
from uuid import uuid4

from . import cache
from .catalog import get_model
from .compose import build_override, dump_compose_yaml
from .controller import Selection, validate
from .launch import resolve_custom_launch

ROOT = Path(__file__).resolve().parents[1]
OWNER = "org.voxstack.switch-owner"
PROJECT = "com.docker.compose.project"
SERVICE = "com.docker.compose.service"
PROBE_HTTP = """import json, os, urllib.error, urllib.request
key = os.getenv('SERVICE_API_KEY')
headers = {'Authorization': 'Bearer ' + key} if key else {}
def get(path):
    try:
        with urllib.request.urlopen(urllib.request.Request('http://127.0.0.1:8100' + path, headers=headers), timeout=8) as response:
            return json.load(response)
    except urllib.error.HTTPError as exc:
        return json.load(exc)
"""
PROBE = PROBE_HTTP + "print(json.dumps({'ready': get('/ready'), 'inventory': get('/engines')}))\n"


def cpu_manifest(selection: Selection) -> tuple[dict, dict[str, tuple[str, str]]]:
    errors = validate(selection)
    if errors:
        raise ValueError("; ".join(row["message"] for row in errors))
    expected = {}
    for role, model_id in (("stt", selection.stt_id), ("tts", selection.tts_id)):
        if not model_id:
            continue
        spec = get_model(model_id)
        if spec is None or spec.runtime != "custom-harness" or resolve_custom_launch(spec, "cpu").dockerfile is None:
            raise ValueError("Switch requires locally buildable CPU custom engines")
        expected[spec.family] = (role, spec.id)
    if not expected:
        raise ValueError("Select at least one CPU speech model")
    return build_override(selection), expected


def _run(argv: list[str], env: dict[str, str], *, timeout: float = 45) -> str:
    result = subprocess.run(argv, cwd=ROOT, env=env, capture_output=True, text=True, timeout=timeout)
    if result.returncode:
        raise RuntimeError((result.stderr or result.stdout).strip()[-3000:])
    return result.stdout


def owned_containers(project: str, token: str, env: dict[str, str]) -> list[dict[str, Any]]:
    ids = _run(["docker", "ps", "-aq", "--filter", f"label={PROJECT}={project}"], env).split()
    items = json.loads(_run(["docker", "inspect", *ids], env)) if ids else []
    for item in items:
        labels = item["Config"].get("Labels") or {}
        host = item["HostConfig"]
        if (labels.get(OWNER) != token or labels.get(PROJECT) != project or
                host.get("DeviceRequests") or host.get("Devices") or host.get("Privileged") or
                host.get("Runtime") == "nvidia"):
            raise RuntimeError(f"Project {project!r} contains an unowned or device-attached container; refusing to switch")
    return items


def _preflight_port(port: int, owned: list[dict[str, Any]]) -> None:
    if not port or any(
        binding["HostPort"] == str(port)
        for item in owned if item["State"]["Running"]
        for bindings in (item["NetworkSettings"].get("Ports") or {}).values()
        for binding in bindings or []
    ):
        return
    try:
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", port))
    except OSError as exc:
        raise RuntimeError(f"Gateway port {port} is unavailable; choose --api-port before switching") from exc


def _require_local_daemon(env: dict[str, str]) -> None:
    endpoint = env.get("DOCKER_HOST") if not env.get("DOCKER_CONTEXT") else None
    if not endpoint:
        endpoint = _run(["docker", "context", "inspect", "--format", "{{.Endpoints.docker.Host}}"], env).strip()
    if not endpoint.startswith("unix://"):
        raise RuntimeError("Switch requires a local Docker Unix socket")


def observation_matches(observation: dict, expected: dict[str, tuple[str, str]]) -> bool:
    inventory = observation.get("inventory", {})
    rows = inventory.get("data")
    return (
        observation.get("ready", {}).get("status") == "ready"
        and inventory.get("managed") is True
        and isinstance(rows, list) and len(rows) == len(expected)
        and {row.get("id"): (row.get("role"), row.get("model"), row.get("status"))
             for row in rows if isinstance(row, dict)}
        == {engine: (role, model, "ready") for engine, (role, model) in expected.items()}
    )


def _validate_request(project: str, port: int, timeout: int) -> None:
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,47}", project):
        raise ValueError("Use a lowercase Compose project name (at most 48 characters)")
    if not 0 <= port <= 65535 or timeout < 1:
        raise ValueError("Invalid API port or timeout")


def apply_switch(project: str, selection: Selection, port: int, state: Path, timeout: int) -> str:
    _validate_request(project, port, timeout)
    tree, expected = cpu_manifest(selection)
    candidates = {"api", *expected}
    env = {key: value for key, value in os.environ.items() if not key.startswith("COMPOSE_")}
    env["VOXSTACK_SWITCH_PORT"] = str(port)
    _require_local_daemon(env)
    directory = state / project
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (directory / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        owner_file = directory / "owner"
        if not owner_file.exists():
            owner_file.write_text("owner-" + uuid4().hex, encoding="utf-8")
        token = owner_file.read_text(encoding="utf-8").strip()
        if not re.fullmatch(r"owner-[0-9a-f]{32}", token):
            raise RuntimeError("Project ownership file is invalid")
        previous = owned_containers(project, token, env)
        _preflight_port(port, previous)
        explicit_cache = env.get(cache.ENV_NAME, "").strip()
        if explicit_cache and cache.is_named_volume(explicit_cache):
            _run(["docker", "volume", "inspect", explicit_cache], env)
            tree["volumes"][explicit_cache] = {"external": True}
        for service in candidates:
            config = tree["services"][service]
            config["labels"] = {OWNER: token}
            config["image"] = f"voxstack-switch-{project}:{service}"
            config["runtime"] = "runc"
            if service != "api":
                config.pop("ports", None)
                if env.get("HF_HUB_OFFLINE") == "1":
                    config["environment"]["HF_HUB_OFFLINE"] = "1"
                if env.get("OMP_NUM_THREADS", "").isdigit():
                    config["environment"]["OMP_NUM_THREADS"] = env["OMP_NUM_THREADS"]
        candidate = directory / "candidate.yaml"
        candidate.write_text(dump_compose_yaml(tree), encoding="utf-8")
        prefix = ["docker", "compose", "--env-file", "/dev/null", "-p", project,
                  "-f", str(ROOT / "deploy/compose.yaml"), "-f", str(candidate),
                  "-f", str(ROOT / "deploy/switch.compose.yaml")]
        resolved = json.loads(_run([*prefix, "config", "--format", "json"], env))["services"]
        if ({"vllm", "vllm-tts"}.intersection(resolved) or
                set(resolved["api"].get("depends_on", {})) != set(expected)):
            raise RuntimeError("Resolved project would start unexpected services; refusing to switch")
        for service in candidates:
            cfg = resolved[service]
            if cfg.get("gpus") or cfg.get("deploy", {}).get("resources", {}).get("reservations", {}).get("devices"):
                raise RuntimeError("Resolved project requests devices; refusing to switch")
            if service != "api" and (cfg.get("depends_on") or cfg.get("ports")):
                raise RuntimeError("Resolved engine is not internal and standalone; refusing to switch")
        _run([*prefix, "build", *sorted(candidates)], env, timeout=1800)
        previous = owned_containers(project, token, env)  # resnapshot after the build
        _preflight_port(port, previous)
        running = [item["Id"] for item in previous if item["State"]["Running"]]
        old = [item["Id"] for item in previous if item["Config"]["Labels"].get(SERVICE) not in candidates]
        try:
            if running:
                _run(["docker", "stop", *running], env)
            _run([*prefix, "up", "-d", "--wait", "--wait-timeout", str(timeout), "api"], env, timeout=timeout + 30)
            deadline = time.monotonic() + timeout
            observation: dict = {}
            while True:
                observation = json.loads(_run([*prefix, "exec", "-T", "api", "python", "-c", PROBE], env))
                if observation_matches(observation, expected):
                    break
                if time.monotonic() >= deadline:
                    raise RuntimeError(f"Gateway did not report the selected models: {observation.get('ready')}")
                time.sleep(2)
            if old:
                _run(["docker", "rm", *old], env)  # stopped, verified IDs only
        except (RuntimeError, subprocess.TimeoutExpired) as exc:
            raise RuntimeError(f"{exc}\nProject {project!r} may be stopped or partially switched. "
                               f"Inspect docker compose logs using {candidate}. "
                               f"Retry the previous selection from {directory / 'last-good.json'} if present.") from exc
        good = directory / "last-good.json"
        address = _run([*prefix, "port", "api", "8100"], env).strip()
        pending = good.with_suffix(".tmp")
        pending.write_text(json.dumps({"stt": selection.stt_id, "tts": selection.tts_id, "api_port": port}, indent=2) + "\n",
                           encoding="utf-8")
        pending.replace(good)
        return address


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", required=True)
    parser.add_argument("--stt")
    parser.add_argument("--tts")
    parser.add_argument("--api-port", type=int, default=8100)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--state-dir", type=Path, default=Path.home() / ".local/state/voxstack/switch")
    parser.add_argument("--apply", action="store_true", help="actually build and switch the owned project")
    args = parser.parse_args(argv)
    try:
        _validate_request(args.project, args.api_port, args.timeout)
        selection = Selection(stt_id=args.stt, tts_id=args.tts, stt_device="cpu", tts_device="cpu")
        if not args.apply:
            _, expected = cpu_manifest(selection)
            print(json.dumps({"project": args.project, "device": "cpu", "models": expected, "applied": False}))
        else:
            address = apply_switch(args.project, selection, args.api_port, args.state_dir, args.timeout)
            print(f"{args.project} is ready at http://{address}")
        return 0
    except (ValueError, RuntimeError, OSError, subprocess.TimeoutExpired) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
