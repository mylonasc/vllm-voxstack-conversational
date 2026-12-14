"""Docker-backed ServiceManager (S05): stdlib-only, injectable, never raises.

Wraps the ``docker`` CLI via :mod:`subprocess` and probes the harness HTTP
surface (``/health``, ``/ready``) via :mod:`urllib`, mirroring
``apps/supervisor/vllm_supervisor.py`` style. No docker SDK, no httpx.

The class below structurally implements the ``ServiceManager`` protocol from
``factory/services/manager.py`` (same method names: ``list_services``,
``status``, ``start``, ``stop``, ``logs``, ``wait_ready``). Optional extras
(``extra_env``, ``lines``) have defaults so every protocol call shape keeps
working.

All docker/HTTP interactions are best-effort with typed results: a missing
``docker`` binary, a down daemon, or an unknown family yields an error dict
(or ``False`` / ``""``) instead of raising. ``runner`` and ``http_get`` are
injectable so unit tests run without docker.
"""

from __future__ import annotations

import json
import subprocess
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from typing import Any

from ..catalog import get_model
from .descriptor import describe_family, docker_run_args
from .descriptor import list_services as _list_descriptors

_NAME_PREFIX = "voxstack-"
_HTTP_TIMEOUT = 2.0
_POLL_INTERVAL = 2.0

Runner = Callable[[Sequence[str]], Any]
HttpGet = Callable[[str], tuple[int, bytes]]


def _container_name(family: str) -> str:
    return f"{_NAME_PREFIX}{family}"


def uses_gpu(host_config: dict) -> bool:
    return host_config.get("Runtime") == "nvidia" or any(
        req.get("Driver") == "nvidia" or any("gpu" in caps for caps in req.get("Capabilities") or ())
        for req in host_config.get("DeviceRequests") or ()
    )


def _default_runner(cmd: Sequence[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(list(cmd), check=True, capture_output=True, text=True)


def _default_http_get(url: str) -> tuple[int, bytes]:
    """GET ``url`` with a short timeout; never raises.

    ``urllib`` raises :exc:`~urllib.error.HTTPError` for non-2xx statuses,
    so map those back to ``(status, body)``; anything else is ``(0, b"")``.
    """
    try:
        with urllib.request.urlopen(url, timeout=_HTTP_TIMEOUT) as resp:
            return int(resp.status), bytes(resp.read())
    except urllib.error.HTTPError as exc:
        try:
            body = exc.read()
        except Exception:
            body = b""
        return int(exc.code), bytes(body)
    except Exception:
        return 0, b""


def _safe_http_get(http_get: HttpGet, url: str) -> tuple[int, bytes]:
    """Call an injected ``http_get``; a raising fake means ``(0, b"")``."""
    try:
        status, body = http_get(url)
        return int(status), body
    except Exception:
        return 0, b""


def _reports_model(body: bytes, expected: str) -> bool:
    try:
        payload = json.loads(body)
    except (ValueError, UnicodeError):
        return False
    if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
        return False
    for entry in payload["data"]:
        if not isinstance(entry, dict):
            continue
        caps = entry.get("capabilities")
        provenance = caps.get("provenance") if isinstance(caps, dict) else None
        reported = provenance.get("model") if isinstance(provenance, dict) else None
        if (reported or entry.get("id")) == expected:
            return True
    return False


class DockerServiceManager:
    """Lifecycle control via the ``docker`` CLI (S05).

    ``runner(cmd)`` runs one argv and returns a CompletedProcess-like
    (``stdout``/``returncode``); ``http_get(url)`` returns
    ``(status, body)``. Defaults use :mod:`subprocess` and :mod:`urllib`.
    """

    def __init__(
        self, runner: Runner | None = None, http_get: HttpGet | None = None
    ) -> None:
        self._runner = runner if runner is not None else _default_runner
        self._http_get = http_get if http_get is not None else _default_http_get

    # -- queries ------------------------------------------------------
    def list_services(self) -> list[dict]:
        """Return one status dict per known family; never raises."""
        try:
            families = [desc.family for desc in _list_descriptors()]
        except Exception as exc:
            return [{"family": "", "running": False, "error": str(exc)}]
        out: list[dict] = []
        for family in families:
            try:
                out.append(self.status(family))
            except Exception as exc:  # pragma: no cover - defensive
                out.append({"family": family, "running": False, "error": str(exc)})
        return out

    def status(self, family: str) -> dict:
        """Return ``{'family', 'running', 'port', 'health', ...}``; never raises."""
        name = _container_name(family)
        desc = describe_family(family)
        if desc is None:
            return {
                "family": family,
                "name": name,
                "running": False,
                "port": None,
                "health": "unknown",
                "error": f"unknown family {family!r}",
            }
        info: dict = {
            "family": family,
            "name": name,
            "running": False,
            "port": desc.host_port,
            "health": "unknown",
            "health_url": desc.health_url,
            "ready_url": desc.ready_url,
        }
        running, device = self._inspect_state(name)
        if device:
            info["device"] = device
        if not running:
            return info
        info["running"] = True
        if not desc.health_url:
            return info
        code, _ = _safe_http_get(self._http_get, desc.health_url)
        info["health_status"] = code
        if code == 200:
            info["health"] = "ok"
        elif code == 0:
            info["health"] = "unknown"
        else:
            info["health"] = "unhealthy"
        return info

    # -- lifecycle ----------------------------------------------------
    def start(
        self,
        family: str,
        device: str = "auto",
        extra_env: dict[str, str] | None = None,
        *,
        model_id: str | None = None,
    ) -> dict:
        """Run the family detached; failures return ``{'started': False, ...}``."""
        name = _container_name(family)
        desc = describe_family(family)
        if desc is None:
            return {
                "started": False,
                "running": False,
                "family": family,
                "name": name,
                "port": None,
                "device": device,
                "error": f"unknown family {family!r}",
            }
        try:
            cmd = docker_run_args(desc, device=device, extra_env=extra_env, model_id=model_id)
            result = self._runner([cmd[0], cmd[1], "-d", *cmd[2:]])
        except subprocess.CalledProcessError as exc:
            detail = str(exc.stderr or exc.stdout or exc).strip()
            return self._start_error(family, name, desc.host_port, device, detail)
        except FileNotFoundError as exc:
            return self._start_error(
                family, name, desc.host_port, device, f"docker not found: {exc}"
            )
        except OSError as exc:
            return self._start_error(family, name, desc.host_port, device, str(exc))
        except Exception as exc:
            return self._start_error(family, name, desc.host_port, device, str(exc))
        if getattr(result, "returncode", 0) not in (0, None):
            detail = str(
                getattr(result, "stderr", "")
                or getattr(result, "stdout", "")
                or "docker run failed"
            ).strip()
            return self._start_error(family, name, desc.host_port, device, detail)
        container_id = str(getattr(result, "stdout", "") or "").strip()
        return {
            "started": True,
            "running": True,
            "family": family,
            "name": name,
            "port": desc.host_port,
            "device": "cuda" if "--gpus" in cmd else "cpu",
            "image": cmd[-1],
            "container_id": container_id,
        }

    @staticmethod
    def _start_error(
        family: str, name: str, port: int | None, device: str, error: str
    ) -> dict:
        return {
            "started": False,
            "running": False,
            "family": family,
            "name": name,
            "port": port,
            "device": device,
            "error": error,
        }

    def stop(self, family: str) -> dict:
        """Remove the family container; failures return ``{'stopped': False, ...}``."""
        name = _container_name(family)
        if describe_family(family) is None:
            return {
                "stopped": False,
                "running": False,
                "family": family,
                "name": name,
                "error": f"unknown family {family!r}",
            }
        try:
            result = self._runner(["docker", "rm", "-f", name])
        except subprocess.CalledProcessError as exc:
            detail = str(exc.stderr or exc.stdout or exc).strip()
            return {
                "stopped": False,
                "running": False,
                "family": family,
                "name": name,
                "error": detail,
            }
        except FileNotFoundError as exc:
            return {
                "stopped": False,
                "running": False,
                "family": family,
                "name": name,
                "error": f"docker not found: {exc}",
            }
        except (OSError, Exception) as exc:
            return {
                "stopped": False,
                "running": False,
                "family": family,
                "name": name,
                "error": str(exc),
            }
        if getattr(result, "returncode", 0) not in (0, None):
            detail = str(getattr(result, "stderr", "") or "docker rm failed").strip()
            return {
                "stopped": False,
                "running": False,
                "family": family,
                "name": name,
                "error": detail,
            }
        return {"stopped": True, "running": False, "family": family, "name": name}

    def logs(self, family: str, tail: int = 100, lines: int | None = None) -> str:
        """Return ``docker logs --tail N`` output; ``""`` when unavailable."""
        try:
            count = int(lines if lines is not None else tail)
        except (TypeError, ValueError):
            count = 100
        count = max(1, count)
        if describe_family(family) is None:
            return ""
        try:
            result = self._runner(
                ["docker", "logs", "--tail", str(count), _container_name(family)]
            )
        except Exception:
            return ""
        if getattr(result, "returncode", 0) not in (0, None):
            return ""
        try:
            return str(getattr(result, "stdout", "") or "")
        except Exception:
            return ""

    def wait_ready(
        self, family: str, timeout: float = 300.0, *, model_id: str | None = None,
    ) -> bool:
        """Poll readiness and, when requested, verify the active model identity."""
        try:
            desc = describe_family(family)
            if desc is None or not desc.ready_url:
                return False
            if model_id is not None:
                spec = get_model(model_id)
                if (spec is None or spec.family != family or spec.runtime != "custom-harness"
                        or not desc.models_url):
                    return False
            try:
                timeout_s = max(0.0, float(timeout))
            except (TypeError, ValueError):
                return False
            url = desc.ready_url
            deadline = time.monotonic() + timeout_s
            while True:
                code, body = _safe_http_get(self._http_get, url)
                if code == 200:
                    if model_id is None:
                        return True
                    assert desc.models_url is not None
                    if url != desc.models_url:
                        code, body = _safe_http_get(self._http_get, desc.models_url)
                    if code == 200 and _reports_model(body, model_id):
                        return True
                now = time.monotonic()
                if now >= deadline:
                    return False
                delay = min(_POLL_INTERVAL, deadline - now)
                if delay > 0:
                    time.sleep(delay)
        except Exception:
            return False

    # -- internals ----------------------------------------------------
    def _inspect_state(self, name: str) -> tuple[bool, str]:
        try:
            result = self._runner(["docker", "inspect", "-f", (
                '{{.State.Running}} {{.HostConfig.Runtime}} {{json .HostConfig.DeviceRequests}}'
            ), name])
            state, *fields = result.stdout.strip().split(maxsplit=2)
            device = ""
            if len(fields) == 2:
                host = {"Runtime": fields[0], "DeviceRequests": json.loads(fields[1])}
                device = "cuda" if uses_gpu(host) else "cpu"
            return state == "true", device
        except Exception:
            return False, ""


__all__ = ["DockerServiceManager"]
