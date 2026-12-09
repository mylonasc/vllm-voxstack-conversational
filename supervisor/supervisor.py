#!/usr/bin/env python3
"""Tiny process supervisor for the vLLM container.

vLLM serves exactly one model per process and has no API for loading or
unloading models at runtime.  This supervisor gives the admin UI a stable
control plane by owning the ``vllm serve`` child process:

* ``GET  /health``    supervisor liveness (always 200 while running)
* ``GET  /ready``     whether the child is serving and ``/health`` is green
* ``GET  /status``    phase, model, PID, GPU usage, current arguments
* ``GET  /logs``      tail of the child's stdout/stderr
* ``POST /load``      stop the current child and start a new model
* ``POST /unload``    stop the child and free the GPU
* ``POST /restart``   restart the child with its current arguments

Two model families are supported.  Voxtral streaming-ASR models use the
standard vLLM server flags (``--tokenizer-mode mistral`` plus a compilation
default).  Qwen3-TTS models are served through vLLM-Omni and need the
``--omni`` runtime with ``--trust-remote-code``.  The family is selected with
``MODEL_FAMILY`` (``auto`` infers it from the model id) so one container image
can serve either family.  The container serves exactly one model at a time.

Only the Python standard library is used, so it can run in the vLLM image
without extra dependencies.  The HTTP port (default 8001) is internal to the
Compose network and must not be published.
"""

from __future__ import annotations

import contextlib
import hmac
import json
import logging
import os
import re
import shlex
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

LOG = logging.getLogger("vllm-supervisor")

DEFAULT_MODEL = "mistralai/Voxtral-Mini-4B-Realtime-2602"
DEFAULT_COMPILATION = {"cudagraph_mode": "PIECEWISE"}

FAMILY_VOXTRAL = "voxtral"
FAMILY_QWEN_TTS = "qwen3-tts"

# Fused single-stage Qwen3-TTS deployment shipped inside the vLLM-Omni image.
# One stage means one memory pool, which fits alongside the STT engine on a
# 24 GB card.  Pinned to the image's vLLM-Omni release; override per load with
# --deploy-config in extra_args if you need the two-stage pipeline instead.
_QWEN_FUSED_DEPLOY_CONFIG = (
    "/usr/local/lib/python3.12/dist-packages/vllm_omni/deploy/"
    "qwen3_tts_fused_single_gpu.yaml"
)

MODEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*(?:/[A-Za-z0-9][A-Za-z0-9._-]*)?$")
RESERVED_ARGS = {
    "--port",
    "--host",
    "--model",
    "--model-tag",
    "--api-key-file",
    "--omni",
}


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() not in {"0", "false", "no", "off", ""}


def _default_model() -> str:
    for name in ("MODEL", "VOXTRAL_MODEL"):
        value = os.getenv(name, "").strip()
        if value:
            return value
    return DEFAULT_MODEL


def infer_family(model: str) -> str:
    """Infer the serving family from a model id.

    Qwen3-TTS model ids contain both ``qwen`` and ``tts`` (for example
    ``Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice``).  Everything else uses the
    standard Voxtral/vLLM flags.
    """

    lowered = model.lower()
    if "qwen" in lowered and "tts" in lowered:
        return FAMILY_QWEN_TTS
    return FAMILY_VOXTRAL


def normalize_family(value: str | None, model: str) -> str:
    """Resolve ``MODEL_FAMILY`` to a supported family name."""

    if value is None or not value.strip() or value.strip().lower() == "auto":
        return infer_family(model)
    normalized = value.strip().lower().replace("_", "-")
    if normalized in {FAMILY_VOXTRAL, "mistral", "stt", "asr"}:
        return FAMILY_VOXTRAL
    if normalized in {FAMILY_QWEN_TTS, "qwen", "qwen-tts", "tts"}:
        return FAMILY_QWEN_TTS
    raise ValueError(
        f"model_family must be 'auto', '{FAMILY_VOXTRAL}' or "
        f"'{FAMILY_QWEN_TTS}', got {value!r}"
    )


def _default_compilation_config(family: str) -> dict[str, Any] | None:
    raw = os.getenv("VLLM_COMPILATION_CONFIG")
    if raw is None or not raw.strip():
        # Unset or empty keeps the recommended Voxtral setting, while Qwen3-TTS
        # served by vLLM-Omni defaults to no compilation override.  Set the
        # variable to ``null`` to disable it explicitly.
        if family == FAMILY_QWEN_TTS:
            return None
        return dict(DEFAULT_COMPILATION)
    raw = raw.strip()
    if raw.lower() in {"null", "none"}:
        return None
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        LOG.warning("Ignoring invalid VLLM_COMPILATION_CONFIG=%r", raw)
        if family == FAMILY_QWEN_TTS:
            return None
        return dict(DEFAULT_COMPILATION)
    return value if isinstance(value, dict) else None


def _defaults() -> dict[str, Any]:
    model = _default_model()
    family = normalize_family(os.getenv("MODEL_FAMILY", "auto"), model)
    return {
        "model": model,
        "model_family": family,
        "max_model_len": _env_int("VLLM_MAX_MODEL_LEN", 8192),
        "kv_cache_memory_bytes": _env_int("VLLM_KV_CACHE_MEMORY_BYTES", 0),
        "gpu_memory_utilization": _env_float("VLLM_GPU_MEMORY_UTILIZATION", 0.90),
        "compilation_config": _default_compilation_config(family),
        "extra_args": shlex.split(os.getenv("VLLM_EXTRA_ARGS", "")),
    }


@dataclass
class LoadOptions:
    model: str
    model_family: str = FAMILY_VOXTRAL
    max_model_len: int | None = None
    kv_cache_memory_bytes: int | None = None
    gpu_memory_utilization: float | None = None
    compilation_config: dict[str, Any] | None = None
    extra_args: list[str] = field(default_factory=list)

    @classmethod
    def from_payload(cls, payload: dict[str, Any], defaults: dict[str, Any]) -> LoadOptions:
        if not isinstance(payload, dict):
            raise ValueError("request body must be a JSON object")
        model = str(payload.get("model") or defaults["model"]).strip()
        validate_model(model)

        if "model_family" in payload or "family" in payload:
            raw_family = payload.get("model_family", payload.get("family"))
            family = normalize_family(str(raw_family), model)
        elif "model" in payload and payload.get("model") != defaults.get("model"):
            # A new model id without an explicit family follows the id, so
            # switching from Voxtral to Qwen3-TTS (or back) picks the right
            # runtime flags automatically.
            family = infer_family(model)
        else:
            family = normalize_family(
                str(defaults.get("model_family") or "auto"), model
            )

        max_len = payload.get("max_model_len", defaults.get("max_model_len"))
        if max_len is not None:
            max_len = _as_int(max_len, "max_model_len", 128, 1_048_576)

        kv_bytes = payload.get("kv_cache_memory_bytes", defaults.get("kv_cache_memory_bytes"))
        if kv_bytes is not None:
            kv_bytes = _as_int(kv_bytes, "kv_cache_memory_bytes", 0, 1_099_511_627_776)

        gpu_util = payload.get(
            "gpu_memory_utilization", defaults.get("gpu_memory_utilization")
        )
        if gpu_util is not None:
            try:
                gpu_util = float(gpu_util)
            except (TypeError, ValueError) as exc:
                raise ValueError("gpu_memory_utilization must be a number") from exc
            if not 0.05 <= gpu_util <= 1.0:
                raise ValueError("gpu_memory_utilization must be between 0.05 and 1.0")

        if "compilation_config" in payload:
            compilation = payload["compilation_config"]
            if compilation is not None and not isinstance(compilation, dict):
                raise ValueError("compilation_config must be an object or null")
        else:
            compilation = defaults.get("compilation_config")
            if family == FAMILY_QWEN_TTS:
                try:
                    defaults_family = normalize_family(
                        str(defaults.get("model_family") or "auto"),
                        str(defaults.get("model", model)),
                    )
                except ValueError:
                    defaults_family = FAMILY_VOXTRAL
                if defaults_family != FAMILY_QWEN_TTS:
                    # The Voxtral cudagraph default does not apply to the
                    # vLLM-Omni TTS runtime; drop it on family switches unless
                    # the caller set a compilation config explicitly.
                    compilation = None

        extra = payload.get("extra_args", defaults.get("extra_args", []))
        if extra is None:
            extra = []
        if not isinstance(extra, list) or len(extra) > 64:
            raise ValueError("extra_args must be a list of at most 64 strings")
        cleaned: list[str] = []
        for item in extra:
            text = str(item)
            if not text or len(text) > 512 or "\x00" in text:
                raise ValueError("each extra_args entry must be 1-512 printable characters")
            if text in RESERVED_ARGS or text.split("=", 1)[0] in RESERVED_ARGS:
                raise ValueError(f"{text!r} is managed by the supervisor and cannot be overridden")
            cleaned.append(text)

        return cls(
            model=model,
            model_family=family,
            max_model_len=max_len,
            kv_cache_memory_bytes=kv_bytes,
            gpu_memory_utilization=gpu_util,
            compilation_config=compilation,
            extra_args=cleaned,
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "model_family": self.model_family,
            "max_model_len": self.max_model_len,
            "kv_cache_memory_bytes": self.kv_cache_memory_bytes,
            "gpu_memory_utilization": self.gpu_memory_utilization,
            "compilation_config": self.compilation_config,
            "extra_args": self.extra_args,
        }


def _as_int(value: Any, name: str, minimum: int, maximum: int) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be an integer") from exc
    if not minimum <= number <= maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}")
    return number


def validate_model(model: str) -> None:
    if not model or len(model) > 256 or not MODEL_RE.match(model):
        raise ValueError(
            "model must be a Hugging Face id such as 'org/name' "
            "(letters, digits, '.', '_' and '-' only)"
        )
    allowed = os.getenv("ADMIN_ALLOWED_MODELS", "").strip()
    if allowed:
        names = {item.strip() for item in allowed.split(",") if item.strip()}
        if model not in names:
            raise ValueError(f"model {model!r} is not in ADMIN_ALLOWED_MODELS")


def _qwen_stage_overrides(options: LoadOptions) -> dict[str, Any]:
    """Map generic numeric options onto the Qwen3-TTS single-stage pipeline.

    The fused ``qwen3_tts_fused`` deployment runs talker and codec in one
    stage, so every numeric knob applies to stage 0.  (The default two-stage
    pipeline rejects global ``--max-model-len`` / ``--kv-cache-memory-bytes``
    / ``--gpu-memory-utilization`` because they would hit both stages at
    once, and splitting them across two stages wastes VRAM this box does not
    have.)  An explicit ``--deploy-config`` in ``extra_args`` replaces the
    fused default below (argparse last-wins); the stage 0 overrides still
    apply on top.
    """

    overrides: dict[str, dict[str, Any]] = {}
    if options.max_model_len is not None:
        overrides.setdefault("0", {})["max_model_len"] = options.max_model_len
    if options.kv_cache_memory_bytes:
        overrides.setdefault("0", {})["kv_cache_memory_bytes"] = (
            options.kv_cache_memory_bytes
        )
    if options.gpu_memory_utilization is not None:
        overrides.setdefault("0", {})["gpu_memory_utilization"] = (
            options.gpu_memory_utilization
        )
    return overrides


def build_command(options: LoadOptions, port: int) -> list[str]:
    if options.model_family == FAMILY_QWEN_TTS:
        # Qwen3-TTS is served through the vLLM-Omni runtime, which exposes an
        # OpenAI-compatible /v1/audio/speech endpoint.  The fused single-stage
        # deployment fits a shared 24 GB GPU; numeric options are scoped to
        # its one stage via --stage-overrides (see _qwen_stage_overrides).
        # An explicit --deploy-config in extra_args replaces the fused
        # default below.
        command = [
            "vllm",
            "serve",
            options.model,
            "--host",
            "0.0.0.0",
            "--port",
            str(port),
            "--omni",
            "--trust-remote-code",
            "--deploy-config",
            _QWEN_FUSED_DEPLOY_CONFIG,
        ]
        overrides = _qwen_stage_overrides(options)
        if overrides:
            command += ["--stage-overrides", json.dumps(overrides)]
    else:
        command = [
            "vllm",
            "serve",
            options.model,
            "--host",
            "0.0.0.0",
            "--port",
            str(port),
            "--tokenizer-mode",
            "mistral",
        ]
        if options.max_model_len is not None:
            command += ["--max-model-len", str(options.max_model_len)]
        if options.kv_cache_memory_bytes:
            command += ["--kv-cache-memory-bytes", str(options.kv_cache_memory_bytes)]
        if options.gpu_memory_utilization is not None:
            command += ["--gpu-memory-utilization", f"{options.gpu_memory_utilization:g}"]
        if options.compilation_config is not None:
            command += ["--compilation_config", json.dumps(options.compilation_config)]
    command += options.extra_args
    return command


class VLLMManager:
    """Owns at most one ``vllm serve`` child process."""

    def __init__(self) -> None:
        self.port = _env_int("VLLM_PORT", 8000)
        self.defaults = _defaults()
        self.phase = "stopped"
        self.model: str | None = None
        self.options: dict[str, Any] | None = None
        self.command: list[str] | None = None
        self.pid: int | None = None
        self.started_at: float | None = None
        self.ready_at: float | None = None
        self.last_error: str | None = None
        self.proc: subprocess.Popen[str] | None = None
        self._state_lock = threading.RLock()
        self._lifecycle_lock = threading.Lock()
        self._logs: deque[str] = deque(maxlen=_env_int("SUPERVISOR_LOG_LINES", 800))
        self.state_file = Path(
            os.getenv("ADMIN_STATE_FILE", "/cache/vllm-admin/state.json")
        )
        self.restore_last = _env_bool("ADMIN_RESTORE_LAST_MODEL", True)
        self.start_timeout = _env_float("VLLM_START_TIMEOUT", 1800.0)
        self.stop_timeout = _env_float("VLLM_STOP_TIMEOUT", 30.0)

    # -- lifecycle ----------------------------------------------------
    def start_default(self) -> None:
        options = self.defaults
        if self.restore_last:
            restored = self._read_state()
            if restored:
                options = restored
                LOG.info("Restoring last loaded model %s", restored["model"])
        try:
            self.load(options)
        except Exception:
            LOG.exception("Initial model launch failed; supervisor stays up")

    def load(self, payload: dict[str, Any]) -> dict[str, Any]:
        options = LoadOptions.from_payload(payload, self.defaults)
        with self._lifecycle_lock:
            self._stop_locked()
            self._start_locked(options)
        return self.status()

    def restart(self) -> dict[str, Any]:
        with self._lifecycle_lock:
            options = self.options or self.defaults
            self._stop_locked()
            self._start_locked(LoadOptions.from_payload(options, self.defaults))
        return self.status()

    def unload(self) -> dict[str, Any]:
        with self._lifecycle_lock:
            self._stop_locked()
        return self.status()

    def _start_locked(self, options: LoadOptions) -> None:
        command = build_command(options, self.port)
        self._append_log(f"--- starting {options.model} ---")
        LOG.info("Starting: %s", " ".join(shlex.quote(part) for part in command))
        try:
            proc = subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                start_new_session=True,
            )
        except OSError as exc:
            with self._state_lock:
                self.phase = "error"
                self.last_error = f"could not start vLLM: {exc}"
            self._append_log(f"ERROR: could not start vLLM: {exc}")
            raise RuntimeError(f"could not start vLLM: {exc}") from exc

        with self._state_lock:
            self.proc = proc
            self.pid = proc.pid
            self.phase = "starting"
            self.model = options.model
            self.options = options.as_dict()
            self.command = command
            self.started_at = time.time()
            self.ready_at = None
            self.last_error = None

        threading.Thread(target=self._pump_logs, args=(proc,), daemon=True).start()
        threading.Thread(target=self._monitor, args=(proc,), daemon=True).start()

    def _stop_locked(self) -> None:
        with self._state_lock:
            proc = self.proc
            if proc is None:
                self.phase = "stopped"
                self.pid = None
                self.ready_at = None
                return
            self.phase = "stopping"
        self._append_log("--- stopping vLLM ---")
        self._terminate(proc)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            LOG.warning("vLLM did not exit after SIGKILL")
        with self._state_lock:
            if self.proc is proc:
                self.proc = None
                self.pid = None
                self.ready_at = None
                self.phase = "stopped"
        self._append_log("--- vLLM stopped ---")

    def _terminate(self, proc: subprocess.Popen[str]) -> None:
        if proc.poll() is not None:
            return
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            return
        try:
            proc.wait(timeout=self.stop_timeout)
            return
        except subprocess.TimeoutExpired:
            LOG.warning("vLLM ignored SIGTERM for %.0fs; sending SIGKILL", self.stop_timeout)
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)

    def _pump_logs(self, proc: subprocess.Popen[str]) -> None:
        if proc.stdout is None:
            return
        try:
            for line in proc.stdout:
                self._append_log(line.rstrip())
        except Exception:  # pragma: no cover - stream closed during shutdown
            LOG.debug("log pump stopped", exc_info=True)

    def _monitor(self, proc: subprocess.Popen[str]) -> None:
        while proc.poll() is None:
            with self._state_lock:
                phase = self.phase
                started_at = self.started_at
            if phase == "starting":
                if self._healthy():
                    with self._state_lock:
                        if self.proc is proc and self.phase == "starting":
                            self.phase = "ready"
                            self.ready_at = time.time()
                            self.last_error = None
                    self._append_log("--- vLLM is ready ---")
                    self._save_state()
                elif (
                    started_at is not None
                    and time.time() - started_at > self.start_timeout
                ):
                    self._append_log(
                        f"ERROR: vLLM did not become ready within "
                        f"{self.start_timeout:.0f}s"
                    )
                    with self._state_lock:
                        self.last_error = "vLLM start timeout"
                        self.phase = "error"
                    self._terminate(proc)
                    return
            time.sleep(2)

        code = proc.returncode
        with self._state_lock:
            if self.proc is proc:
                self.proc = None
                self.pid = None
                self.ready_at = None
                if self.phase == "stopping":
                    self.phase = "stopped"
                else:
                    self.phase = "error"
                    self.last_error = f"vLLM exited with code {code}"
        self._append_log(f"--- vLLM exited with code {code} ---")

    # -- state / stats ------------------------------------------------
    def _healthy(self) -> bool:
        try:
            with urllib.request.urlopen(
                f"http://127.0.0.1:{self.port}/health", timeout=2
            ) as response:
                return response.status == 200
        except (urllib.error.URLError, OSError):
            return False

    def status(self) -> dict[str, Any]:
        with self._state_lock:
            now = time.time()
            phase = self.phase
            model = self.model
            pid = self.pid
            started_at = self.started_at
            ready_at = self.ready_at
            last_error = self.last_error
            command = self.command
            options = self.options
        gpu = _gpu_info()
        return {
            "phase": phase,
            "model": model,
            "pid": pid,
            "started_at": started_at,
            "ready_at": ready_at,
            "uptime_seconds": round(now - started_at, 1) if started_at else 0,
            "last_error": last_error,
            "command": command,
            "options": options,
            "defaults": self.defaults,
            "port": self.port,
            "gpu": gpu,
            "restore_last_model": self.restore_last,
        }

    def logs(self, lines: int) -> list[str]:
        with self._state_lock:
            items = list(self._logs)
        return items[-lines:] if lines > 0 else []

    def _append_log(self, line: str) -> None:
        with self._state_lock:
            self._logs.append(line)

    # -- persistence --------------------------------------------------
    def _save_state(self) -> None:
        if not self.restore_last or not self.options:
            return
        try:
            self.state_file.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.state_file.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.options, indent=2), encoding="utf-8")
            tmp.replace(self.state_file)
        except OSError:
            LOG.warning("Could not persist admin state to %s", self.state_file, exc_info=True)

    def _read_state(self) -> dict[str, Any] | None:
        try:
            raw = json.loads(self.state_file.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                return None
            validated = LoadOptions.from_payload(raw, self.defaults)
        except (OSError, ValueError, json.JSONDecodeError):
            LOG.warning("Ignoring invalid admin state %s", self.state_file)
            return None
        return validated.as_dict()


def _gpu_info() -> dict[str, Any] | None:
    query = (
        "name,memory.used,memory.total,utilization.gpu,temperature.gpu"
    )
    try:
        raw = subprocess.check_output(
            [
                "nvidia-smi",
                f"--query-gpu={query}",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=4,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None
    if not raw:
        return None
    line = raw.splitlines()[0]
    parts = [part.strip() for part in line.split(",")]
    if len(parts) < 5:
        return None
    try:
        info: dict[str, Any] = {
            "name": parts[0],
            "memory_used_mib": int(float(parts[1])),
            "memory_total_mib": int(float(parts[2])),
            "utilization_percent": int(float(parts[3])),
            "temperature_c": int(float(parts[4])),
        }
    except ValueError:
        return None
    info["processes"] = _gpu_processes()
    return info


def _gpu_processes() -> list[dict[str, Any]]:
    try:
        raw = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,process_name,used_memory",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=4,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return []
    processes = []
    for line in raw.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 3:
            continue
        try:
            processes.append(
                {
                    "pid": int(parts[0]),
                    "name": parts[1],
                    "memory_mib": int(float(parts[2])),
                }
            )
        except ValueError:
            continue
    return processes


class SupervisorHandler(BaseHTTPRequestHandler):
    server_version = "VoxStackSupervisor/2.0"

    @property
    def manager(self) -> VLLMManager:
        return self.server.manager  # type: ignore[attr-defined]

    def log_message(self, format: str, *args: Any) -> None:
        LOG.debug("%s - %s", self.address_string(), format % args)

    # -- helpers ------------------------------------------------------
    def _send_json(self, status: int, payload: Any) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _authorized(self) -> bool:
        expected = os.getenv("SUPERVISOR_API_KEY", "")
        if not expected:
            return True
        supplied = self.headers.get("X-Admin-Key", "")
        if not supplied:
            authorization = self.headers.get("Authorization", "")
            if authorization.lower().startswith("bearer "):
                supplied = authorization[7:].strip()
        if supplied and hmac.compare_digest(supplied, expected):
            return True
        self._send_json(401, {"detail": "invalid supervisor API key"})
        return False

    def _read_json(self) -> dict[str, Any]:
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if length <= 0:
            return {}
        if length > 64 * 1024:
            raise ValueError("request body too large")
        raw = self.rfile.read(length)
        payload = json.loads(raw)
        if not isinstance(payload, dict):
            raise ValueError("request body must be a JSON object")
        return payload

    # -- routes -------------------------------------------------------
    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/health":
            self._send_json(200, {"status": "ok"})
            return
        if parsed.path == "/ready":
            ready = self.manager.phase == "ready" and self.manager._healthy()
            self._send_json(
                200 if ready else 503,
                {"status": "ready" if ready else self.manager.phase},
            )
            return
        if parsed.path in {"/status", "/logs", "/defaults"}:
            if not self._authorized():
                return
            if parsed.path == "/status":
                self._send_json(200, self.manager.status())
            elif parsed.path == "/defaults":
                self._send_json(200, self.manager.defaults)
            else:
                try:
                    lines = int(parse_qs(parsed.query).get("lines", ["200"])[0])
                except ValueError:
                    lines = 200
                lines = max(1, min(lines, 2000))
                self._send_json(200, {"lines": self.manager.logs(lines)})
            return
        if parsed.path == "/":
            self._send_json(
                200,
                {
                    "service": "vllm-supervisor",
                    "endpoints": ["/health", "/ready", "/status", "/logs", "/load", "/unload"],
                },
            )
            return
        self._send_json(404, {"detail": "not found"})

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path not in {"/load", "/unload", "/restart"}:
            self._send_json(404, {"detail": "not found"})
            return
        if not self._authorized():
            return
        try:
            payload = self._read_json() if parsed.path == "/load" else {}
            if parsed.path == "/load":
                status = self.manager.load(payload)
            elif parsed.path == "/unload":
                status = self.manager.unload()
            else:
                status = self.manager.restart()
        except ValueError as exc:
            self._send_json(400, {"detail": str(exc)})
            return
        except RuntimeError as exc:
            self._send_json(500, {"detail": str(exc)})
            return
        except Exception as exc:  # pragma: no cover - defensive
            LOG.exception("Control request failed")
            self._send_json(500, {"detail": f"internal error: {exc}"})
            return
        self._send_json(202, status)


def main() -> int:
    logging.basicConfig(
        level=getattr(logging, os.getenv("LOG_LEVEL", "INFO").upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    manager = VLLMManager()
    port = _env_int("SUPERVISOR_PORT", 8001)
    server = ThreadingHTTPServer(("0.0.0.0", port), SupervisorHandler)
    server.daemon_threads = True
    server.manager = manager  # type: ignore[attr-defined]

    stop_event = threading.Event()

    def _shutdown(signum: int, _frame: Any) -> None:
        LOG.info("Received signal %s; shutting down", signum)
        stop_event.set()

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)

    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    LOG.info("Supervisor listening on :%d (vLLM port %d)", port, manager.port)
    manager.start_default()

    stop_event.wait()
    server.shutdown()
    manager.unload()
    server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
