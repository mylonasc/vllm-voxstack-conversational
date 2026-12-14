"""TUI state store: snapshots + actions, no curses (unit-testable).

:class:`Store` glues the existing control planes together for the TUI:

* custom-harness engines via the ``ServiceManager`` protocol
  (``DockerServiceManager`` live, ``FakeServiceManager`` in tests),
* compose-stack services (``vllm``, ``vllm-tts``, ``api``, ``admin``,
  ``agent``) via :class:`ComposeClient`,
* model selection via the factory catalog / ``DesiredState`` file /
  ``controller.validate`` + ``compose.build_override``.

Every method never raises: docker/HTTP failures surface as result dicts
or ``"unknown"`` fields, and human-readable notes land in
:attr:`Store.messages` for the status bar.
"""

from __future__ import annotations

import subprocess
import time
import urllib.request
from collections import Counter, deque
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

from .. import compose as _compose
from .. import controller as _controller
from ..active import DEFAULT_LLM_MODEL, DEFAULT_STT_ID, DEFAULT_TTS_ID
from ..catalog import get_model, list_models
from ..services.descriptor import list_services
from ..services.manager import FakeServiceManager
from ..services.state import DesiredState, load_state, save_state
from . import images as _images
from .compose_client import ComposeClient, StackService
from .deployment import PROJECT, Deployment, apply, prepare

_HTTP_TIMEOUT = 1.5


@dataclass
class EngineRow:
    family: str
    image: str
    port: int | None
    running: bool
    health: str
    ready: bool | None
    model: str | None
    pending_device: str = "auto"
    pending_model: str | None = None
    image_present: bool | None = None
    role: str = ""
    runtime: str = "custom-harness"
    device: str = ""
    compose_row: StackService | None = None
    binding: str = "unknown"
    configured_model: str | None = None

    @property
    def key(self) -> tuple:
        target = self.compose_row
        return (self.family, target.project, target.service, target.container) if target else (self.family,)


@dataclass
class GpuInfo:
    available: bool
    text: str


@dataclass
class SelectionView:
    stt_id: str | None
    tts_id: str | None
    llm_model: str
    stt_device: str
    tts_device: str


def _default_http_get(url: str) -> tuple[int, bytes]:
    try:
        with urllib.request.urlopen(url, timeout=_HTTP_TIMEOUT) as resp:
            return int(resp.status), bytes(resp.read())
    except Exception:
        return 0, b""


def _active_model(models_url: str | None, http_get) -> tuple[bool | None, str | None]:
    """Return ``(ready, model_id)`` from a harness ``/v1/models`` probe."""
    if not models_url:
        return None, None
    try:
        code, body = http_get(models_url)
    except Exception:
        return None, None
    if code != 200:
        return (False if code else None), None
    try:
        import json as _json

        payload = _json.loads(body)
    except (ValueError, UnicodeError):
        return True, None
    model: str | None = None
    try:
        entries = payload.get("data") if isinstance(payload, dict) else None
        first = entries[0] if entries else None
        if isinstance(first, dict):
            caps = first.get("capabilities")
            prov = caps.get("provenance") if isinstance(caps, dict) else None
            reported = prov.get("model") if isinstance(prov, dict) else None
            model = reported or first.get("id")
    except Exception:
        model = None
    return True, model


def family_roles() -> dict[str, str]:
    """Map serving family -> catalog role (custom-harness families only)."""
    try:
        return {m.serving.family: m.role for m in list_models()
                if m.serving is not None and m.runtime == "custom-harness"}
    except Exception:
        return {}


def gpu_summary(runner=None) -> GpuInfo:
    """One-line ``nvidia-smi`` VRAM summary; ``available=False`` when absent."""
    cmd = [
        "nvidia-smi", "--query-gpu=memory.used,memory.total",
        "--format=csv,noheader,nounits",
    ]
    try:
        if runner is None:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
            if result.returncode != 0:
                return GpuInfo(False, "GPU: n/a")
            out = result.stdout
        else:
            out = str(runner(cmd))
    except Exception:
        return GpuInfo(False, "GPU: n/a")
    try:
        used, total = (part.strip() for part in str(out).split(","))
        return GpuInfo(True, f"GPU {round(int(used) / 1024)}G/{round(int(total) / 1024)}G")
    except Exception:
        return GpuInfo(False, "GPU: n/a")


class Store:
    """Mutable TUI state; call :meth:`refresh` from a background thread."""

    def __init__(
        self,
        manager=None,
        compose: ComposeClient | None = None,
        state_path: str | Path | None = None,
        http_get=None,
        docker_runner=None,
    ) -> None:
        self.manager = manager if manager is not None else FakeServiceManager()
        if compose is not None:
            self.compose = compose
        else:
            try:
                extra = tuple(family_roles())
            except Exception:
                extra = ()
            self.compose = ComposeClient(extra_services=extra)
        default_state = Path.home() / ".config" / "voxstack" / "desired.json"
        self.state_path = Path(state_path) if state_path else default_state
        self._http_get = http_get if http_get is not None else _default_http_get
        self._docker_runner = docker_runner
        self.build_logs: dict[str, str] = {}
        self.engines: list[EngineRow] = []
        self.stack: list[StackService] = []
        self.stack_error: str | None = None
        self.gpu = GpuInfo(False, "GPU: n/a")
        self.selection = SelectionView(
            stt_id=DEFAULT_STT_ID,
            tts_id=DEFAULT_TTS_ID,
            llm_model=DEFAULT_LLM_MODEL,
            stt_device="auto",
            tts_device="auto",
        )
        self.messages: deque[str] = deque(maxlen=20)
        self.refreshed_at: float = 0.0
        self.load_selection()

    # -- messaging ------------------------------------------------------
    def note(self, message: str) -> None:
        self.messages.append(f"{time.strftime('%H:%M:%S')} {message}")

    @property
    def last_message(self) -> str:
        return self.messages[-1] if self.messages else ""

    # -- snapshots ------------------------------------------------------
    def refresh(self, lock=None) -> None:
        """Collect outside the UI lock; hold it only to publish the snapshot."""
        engines = None
        try:
            engines = self._engine_rows()
        except Exception as exc:  # pragma: no cover - defensive
            self.note(f"engine refresh failed: {exc}")
        error = None
        try:
            stack = self.compose.list_stack()
        except Exception as exc:
            stack = []
            error = f"Stack discovery failed: {exc}"
        if engines is not None and error is None:
            engines.extend(self._compose_engines(stack))
        gpu = gpu_summary()
        with lock if lock is not None else nullcontext():
            if engines is not None:
                previous = {row.key: row for row in self.engines}
                for row in engines:
                    if old := previous.get(row.key):
                        row.pending_device = old.pending_device
                        row.pending_model = old.pending_model
                self.engines = engines
            self.stack = stack
            self.stack_error = error
            self.gpu = gpu
            self.refreshed_at = time.time()

    def _engine_rows(self) -> list[EngineRow]:
        rows: list[EngineRow] = []
        try:
            statuses = {s.get("family"): s for s in self.manager.list_services()}
        except Exception:
            statuses = {}
        roles = family_roles()
        for desc in list_services():
            fam = desc.family
            if fam not in roles:
                continue
            st = statuses.get(fam) or {}
            running = bool(st.get("running"))
            health = str(st.get("health") or ("unknown" if running else "down"))
            ready: bool | None = None
            model: str | None = None
            if running:
                ready_url = desc.ready_url or ""
                if ready_url.endswith("/v1/models"):
                    ready, model = _active_model(desc.models_url, self._http_get)
                elif desc.ready_url:
                    try:
                        code, _ = self._http_get(desc.ready_url)
                    except Exception:
                        code = 0
                    ready = True if code == 200 else (False if code else None)
                    _, model = _active_model(desc.models_url, self._http_get)
            try:
                present = _images.image_present(desc.image, self._docker_runner)
            except Exception:
                present = None
            rows.append(
                EngineRow(
                    family=fam,
                    image=desc.image,
                    port=desc.host_port,
                    running=running,
                    health=health,
                    ready=ready,
                    model=model,
                    image_present=present,
                    role=roles[fam],
                    device=st.get("device", ""),
                )
            )
        return rows

    def _compose_engines(self, stack: list[StackService]) -> list[EngineRow]:
        roles = family_roles()
        inventories = {}
        gateways = Counter(target.project for target in stack if target.service == "api" and target.state == "running")
        replicas = Counter((target.project, target.service) for target in stack if target.container_id)
        for target in stack:
            if target.service == "api" and target.state == "running" and gateways[target.project] == 1:
                try:
                    result = self.compose.gateway_status(target, inventory_only=True)
                    inventories[target.project] = (
                        {(row["role"], row["id"]): row for row in result["inventory"]["data"]},
                        result["hosts"],
                    )
                except Exception:
                    continue  # unknown, not unbound
        engines = []
        for target in stack:
            if target.service == "vllm":
                family, role, runtime = "voxtral", "stt", "vllm"
                configured = target.model or DEFAULT_STT_ID
            elif target.service == "vllm-tts":
                family, role, runtime = "qwen3-tts", "tts", "vllm-omni"
                configured = target.model or DEFAULT_TTS_ID
            elif target.service in roles:
                family, role, runtime = target.service, roles[target.service], "custom-harness"
                configured = target.model
            else:
                continue
            running = target.state == "running"
            inventory, hosts = inventories.get(target.project, (None, {}))
            candidate = (inventory or {}).get((role, family))
            observed = candidate if (
                hosts.get(family) == target.service and replicas[target.project, target.service] == 1
            ) else None
            binding = "unknown"
            if observed:
                binding = "default" if observed.get("default") else "bound"
            elif inventory is not None and candidate is None:
                binding = "unbound"
            ready = (False if not running else observed.get("status") == "ready" if observed else
                     {"healthy": True, "starting": False, "unhealthy": False}.get(target.health))
            engines.append(EngineRow(
                family, target.image, None, running, target.health, ready,
                observed.get("model") if running and observed else None, role=role, runtime=runtime,
                compose_row=target, device=target.device if target.container_id else "cuda", binding=binding,
                configured_model=(observed.get("configured_model") if observed else None) or configured,
            ))
        return engines

    def engines_for(self, role: str) -> list[EngineRow]:
        """Engine rows filtered by catalog role (``stt`` / ``tts``)."""
        try:
            roles = family_roles()
        except Exception:
            roles = {}
        return [r for r in self.engines if (r.role or roles.get(r.family)) == role]

    # -- engine actions -------------------------------------------------
    def variants(self, family: str) -> list[str]:
        """Catalog model ids for *family* (gateway-compatible first)."""
        try:
            specs = [m for m in list_models() if m.serving is not None
                     and m.serving.family == family]
        except Exception:
            return []
        compat = [s.id for s in specs if s.gateway_compatible]
        rest = [s.id for s in specs if not s.gateway_compatible]
        return compat + rest

    def start_engine(
        self, family: str, device: str = "auto", model_id: str | None = None
    ) -> dict:
        try:
            result = self.manager.start(family, device=device, model_id=model_id)
        except TypeError:
            # FakeServiceManager.start(family, device) has no model_id kwarg.
            try:
                result = self.manager.start(family, device=device)
            except Exception as exc:
                return {"ok": False, "error": str(exc)}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}
        ok = bool(result.get("started", result.get("running")))
        self.note(f"start {family}: {'ok' if ok else result.get('error', '?')}")
        return {"ok": ok, **result}

    def stop_engine(self, family: str) -> dict:
        try:
            result = self.manager.stop(family)
        except Exception as exc:
            return {"ok": False, "error": str(exc)}
        ok = "error" not in result
        self.note(f"stop {family}: {'ok' if ok else result.get('error', '?')}")
        return {"ok": ok, **result}

    def restart_engine(
        self, family: str, device: str = "auto", model_id: str | None = None
    ) -> dict:
        """Stop then start (sequential; reports the failing half)."""
        stopped = self.stop_engine(family)
        if not stopped.get("ok"):
            return stopped
        return self.start_engine(family, device=device, model_id=model_id)

    def build_and_start_engine(self, family: str, device: str, model_id: str | None) -> dict:
        built = self.build_engine(family)
        return self.start_engine(family, device, model_id) if built.get("ok") else built

    def build_engine(self, family: str, no_cache: bool = False) -> dict:
        """Build the harness image (minutes); result + log tail noted."""
        tag = next((r.image for r in self.engines if r.family == family), None)
        if tag is None:
            try:
                from ..services.descriptor import describe_family

                desc = describe_family(family)
                tag = desc.image if desc is not None else None
            except Exception:
                tag = None
        try:
            result = _images.build_image(
                family, tag, no_cache=no_cache, runner=self._docker_runner)
        except Exception as exc:
            return {"ok": False, "error": str(exc)}
        if result.get("ok"):
            self.build_logs[family] = str(result.get("log") or "(build ok, no output)")
            self.note(f"build {family}: ok")
        else:
            self.build_logs[family] = str(result.get("error") or "build failed")
            self.note(f"build {family}: {result.get('error', '?')}")
        return result

    def engine_logs(self, family: str, tail: int = 200) -> str:
        try:
            return self.manager.logs(family, tail=tail)
        except Exception as exc:
            return f"<logs unavailable: {exc}>"

    def wait_engine_ready(self, family: str, timeout: float = 300.0) -> bool:
        try:
            return bool(self.manager.wait_ready(family, timeout=timeout))
        except Exception:
            return False

    # -- stack actions --------------------------------------------------
    def stack_op(self, row: StackService, op: str) -> dict:
        try:
            result = self.compose.service_op(row, op)
        except Exception as exc:
            return {"ok": False, "error": str(exc)}
        ok = bool(result.get("ok"))
        self.note(f"{op} {row.target}: {'ok' if ok else result.get('error', '?')}")
        return result

    def stack_down(self, row: StackService) -> dict:
        try:
            result = self.compose.down(row)
        except Exception as exc:
            return {"ok": False, "error": str(exc)}
        self.note(f"down {row.project}: {'ok' if result.get('ok') else result.get('error', '?')}")
        return result

    def stack_logs(self, row: StackService, tail: int = 200) -> str:
        try:
            return self.compose.logs(row, tail=tail)
        except Exception as exc:
            return f"<logs unavailable: {exc}>"

    # -- configuration --------------------------------------------------
    def load_selection(self) -> None:
        state = load_state(self.state_path)
        stt = state.stt_id if "stt" in state.devices else state.stt_id or DEFAULT_STT_ID
        tts = state.tts_id if "tts" in state.devices else state.tts_id or DEFAULT_TTS_ID
        self.selection = SelectionView(
            stt_id=stt,
            tts_id=tts,
            llm_model=state.llm_model or DEFAULT_LLM_MODEL,
            stt_device=(state.devices or {}).get("stt", "auto"),
            tts_device=(state.devices or {}).get("tts", "auto"),
        )

    def save_selection(self) -> dict:
        sel = self.selection
        try:
            save_state(
                self.state_path,
                DesiredState(
                    stt_id=sel.stt_id, tts_id=sel.tts_id,
                    llm_model=sel.llm_model,
                    devices={"stt": sel.stt_device, "tts": sel.tts_device},
                ),
            )
        except Exception as exc:
            self.note(f"save failed: {exc}")
            return {"ok": False, "error": str(exc)}
        self.note(f"saved selection to {self.state_path}")
        return {"ok": True, "path": str(self.state_path)}

    def set_slot(self, slot: str, model_id: str | None) -> dict:
        if slot not in ("stt", "tts"):
            return {"ok": False, "error": f"unknown slot {slot!r}"}
        if model_id is not None:
            try:
                spec = get_model(model_id)
            except Exception as exc:
                return {"ok": False, "error": str(exc)}
            if spec is None or spec.role != slot:
                return {"ok": False,
                        "error": f"{model_id!r} is not a {slot} model"}
        sel = self.selection
        if slot == "stt":
            self.selection = SelectionView(model_id,
                                            sel.tts_id, sel.llm_model,
                                            sel.stt_device, sel.tts_device)
        else:
            self.selection = SelectionView(sel.stt_id,
                                            model_id,
                                            sel.llm_model,
                                            sel.stt_device, sel.tts_device)
        return {"ok": True}

    def set_device(self, role: str, device: str) -> dict:
        if role not in ("stt", "tts"):
            return {"ok": False, "error": f"unknown role {role!r}"}
        if device not in ("auto", "cpu", "cuda"):
            return {"ok": False, "error": f"unknown device {device!r}"}
        sel = self.selection
        if role == "stt":
            self.selection = SelectionView(sel.stt_id, sel.tts_id, sel.llm_model,
                                            device, sel.tts_device)
        else:
            self.selection = SelectionView(sel.stt_id, sel.tts_id, sel.llm_model,
                                            sel.stt_device, device)
        return {"ok": True}

    def set_llm(self, llm_model: str) -> dict:
        if not isinstance(llm_model, str) or not llm_model.strip():
            return {"ok": False, "error": "llm model must be non-blank"}
        sel = self.selection
        self.selection = SelectionView(sel.stt_id, sel.tts_id, llm_model.strip(),
                                        sel.stt_device, sel.tts_device)
        return {"ok": True}

    def _controller_selection(self):  # type: ignore[no-untyped-def]
        sel = self.selection
        return _controller.Selection(
            stt_id=sel.stt_id, tts_id=sel.tts_id, llm_model=sel.llm_model,
            stt_device=sel.stt_device, tts_device=sel.tts_device,
        )

    def plan_preview(self) -> dict:
        """Validate the selection; return actions or errors (never raises)."""
        try:
            errors = _controller.validate(self._controller_selection())
        except Exception as exc:
            return {"ok": False, "errors": [{"code": "internal", "message": str(exc)}]}
        if errors:
            return {"ok": False, "errors": errors}
        try:
            actions = _controller.plan(self._controller_selection())
        except Exception as exc:
            return {"ok": False, "errors": [{"code": "internal", "message": str(exc)}]}
        return {"ok": True, "actions": [
            {"kind": a.kind, "detail": a.detail} for a in actions]}

    def deployment_preview(self, deployment: Deployment) -> list[str]:
        return [f"Project: {PROJECT} (separate from existing stacks)",
                "Build missing images; start the gateway and selected engines.",
                *(f"{role.upper()} ({deployment.devices[family]}): {model}"
                  for family, (role, model) in deployment.expected.items()),
                f"Gateway: http://127.0.0.1:{deployment.port}", "Start the agent separately from Stack."]

    def prepare_deployment(self) -> Deployment:
        return prepare(self._controller_selection())

    def apply_configuration(self, deployment: Deployment) -> dict:
        try:
            apply(self.compose, deployment, self.state_path.with_suffix(".deployment"))
        except (ValueError, OSError, RuntimeError) as exc:
            return {"ok": False, "error": str(exc)}
        self.note(f"{PROJECT} ready: http://127.0.0.1:{deployment.port}")
        return {"ok": True}

    def write_override(self, path: str | None = None) -> dict:
        """Write a compose override for the selection (validates first)."""
        preview = self.plan_preview()
        if not preview.get("ok"):
            return {"ok": False, "errors": preview.get("errors", [])}
        out = path or "compose.factory.yaml"
        try:
            sel = self._controller_selection()
            errors = _controller.validate(sel)
            if errors:
                return {"ok": False, "errors": errors}
            override = _compose.build_override(sel)
            text = _compose.dump_compose_yaml(override)
            Path(out).write_text(text if text.endswith("\n") else text + "\n",
                                 encoding="utf-8")
        except Exception as exc:
            self.note(f"override failed: {exc}")
            return {"ok": False, "error": str(exc)}
        self.note(f"wrote override to {out}")
        return {"ok": True, "path": out}

    def role_models(self, role: str) -> list[str]:
        try:
            return [m.id for m in list_models(role) if m.gateway_compatible]
        except Exception:
            return []


__all__ = [
    "EngineRow",
    "GpuInfo",
    "SelectionView",
    "Store",
    "family_roles",
    "gpu_summary",
]
