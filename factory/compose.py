"""Compose override generation (S09): stdlib-only.

Builds a minimal ``docker compose -f deploy/compose.yaml -f override.yaml``
override from a :class:`factory.controller.Selection`. No yaml library, no
docker calls, no model loads: pure dict + minimal YAML emitter.
"""

from __future__ import annotations

import contextlib
import json
from pathlib import Path


class _Override(dict):
    """Dict wrapper emitted as ``!override`` so compose replaces (not merges).

    Compose otherwise unions dependency keys, bringing unselected engines
    back into the deployment.
    """


_UNSELECTED_PROFILE = "factory-unselected"


def model_family_for_supervisor(spec) -> str:
    """Return the supervisor MODEL_FAMILY for *spec*.

    ``"voxtral"`` for the voxtral family, ``"qwen3-tts"`` for qwen3-tts,
    otherwise ``"auto"``.
    """
    try:
        fam = getattr(spec, "family", "") or ""
        if not fam:
            serving = getattr(spec, "serving", None)
            fam = getattr(serving, "family", "") or "" if serving is not None else ""
        key = str(fam).strip().lower()
        if key == "voxtral":
            return "voxtral"
        if key == "qwen3-tts":
            return "qwen3-tts"
    except Exception:
        pass
    return "auto"


def _norm_device(device) -> str:
    if not isinstance(device, str) or not device:
        return "cpu"
    return device.strip().lower()


def _device_env(family: str, device: str, model_id: str | None = None) -> dict[str, str]:
    """Device-specific env for a custom family (CPU vs CUDA).

    Dockerfiles ship CUDA defaults (cua122 torch, float16/bfloat16,
    cuda backends); CPU runs need float32/onnx/cpu. Model ids are pinned
    from the selection where the server supports it (qwen3-asr,
    faster-whisper); other families bake the model into the image/server.
    """
    norm = _norm_device(device)
    cuda = norm == "cuda"
    if family == "faster-whisper":
        env: dict[str, str] = {
            "WHISPER_DEVICE": "cuda" if cuda else "cpu",
            "WHISPER_COMPUTE_TYPE": "float16" if cuda else "int8",
        }
        if model_id:
            low = model_id.lower()
            for size in ("tiny", "base", "small", "medium", "large-v3", "large"):
                if size in low:
                    env["WHISPER_MODEL_SIZE"] = size
                    break
        return env
    if family == "granite-turboctc":
        return {
            "GRANITE_DEVICE": "cuda" if cuda else "cpu",
            "GRANITE_DTYPE": "float16" if cuda else "float32",
        }
    if family == "qwen3-asr":
        env = {
            "QWEN_ASR_DEVICE": "cuda" if cuda else "cpu",
            "QWEN_ASR_DTYPE": "bfloat16" if cuda else "float32",
        }
        if model_id:
            env["QWEN_ASR_MODEL_ID"] = model_id
        return env
    if family == "nemotron-streaming":
        return {"NEMOTRON_DEVICE": "cuda" if cuda else "cpu"}
    if family == "libra-tts":
        return {"LIBRA_BACKEND": "cuda" if cuda else "onnx"}
    if family == "pocket-tts":
        # Server defaults to cpu; cuda only when explicitly requested.
        if cuda:
            return {"POCKET_DEVICE": "cuda"}
        return {"POCKET_DEVICE": "cpu"}
    if family == "cohere-transcribe":
        # Dedicated vLLM image: no device env; GPU is via deploy reservation.
        return {}
    return {}


def build_override(sel) -> dict:
    """Build a compose override dict ``{"services": {...}}`` for *sel*.

    Rules:

    * STT spec with ``runtime == "vllm"`` ->
      ``services["vllm"] = {"environment": {"MODEL": id,
      "MODEL_FAMILY": fam}}``.
    * TTS spec with ``runtime == "vllm-omni"`` (or ``"vllm"`` for the TTS
      slot) -> ``services["vllm-tts"]`` with the same shape (``qwen3-tts``
      family for the omni runtime).
    * Each ``custom-harness`` spec -> ``services[family]`` with
      ``image``/``ports``/``environment``/``volumes`` plus a ``deploy``
      GPU reservation only when ``device == "cuda"`` and
      ``gpu_class == "exclusive-gpu"``. Device-specific env (CPU float32 /
      onnx vs CUDA float16/bfloat16 / cuda) and the selected model id
      (QWEN_ASR_MODEL_ID, WHISPER_MODEL_SIZE) override image defaults so
      ``--device cpu`` never inherits a CUDA default.
    * Custom services with a repo Dockerfile are buildable with Compose.
      The Cohere wrapper gets its own tag, distinct from its upstream base.
    * Partial and custom selections replace gateway dependencies and put
      unselected residents behind an inactive profile. Custom engine URLs
      use Compose DNS (``http://<family>:<container_port>``).
    * ``None`` ids (or unknown ids) are skipped. Empty selection ->
      ``{"services": {}}``.
    * Host ports follow ``VOXSTACK_PORT_<FAMILY>`` overrides; custom
      services share one weight cache (``VOXSTACK_HF_CACHE``) plus
      ``HF_HOME``/``HF_HUB_CACHE`` env so re-runs never re-download.
    """
    from factory import cache as _cache
    from factory import ports as _ports
    from factory.catalog import get_model
    from factory.services.descriptor import describe_family

    services: dict = {}

    stt_id = getattr(sel, "stt_id", None)
    tts_id = getattr(sel, "tts_id", None)
    stt_device = _norm_device(getattr(sel, "stt_device", "cpu"))
    tts_device = _norm_device(getattr(sel, "tts_device", "cpu"))

    stt_spec = None
    tts_spec = None
    try:
        if stt_id is not None:
            stt_spec = get_model(stt_id)
    except Exception:
        stt_spec = None
    try:
        if tts_id is not None:
            tts_spec = get_model(tts_id)
    except Exception:
        tts_spec = None

    if stt_spec is not None and getattr(stt_spec, "runtime", None) == "vllm":
        services["vllm"] = {
            "environment": {
                "MODEL": getattr(stt_spec, "id", stt_id),
                "MODEL_FAMILY": model_family_for_supervisor(stt_spec),
            }
        }

    if tts_spec is not None and getattr(tts_spec, "runtime", None) in (
        "vllm",
        "vllm-omni",
    ):
        if getattr(tts_spec, "runtime", None) == "vllm-omni":
            fam = "qwen3-tts"
        else:
            fam = model_family_for_supervisor(tts_spec)
        services["vllm-tts"] = {
            "environment": {
                "MODEL": getattr(tts_spec, "id", tts_id),
                "MODEL_FAMILY": fam,
            }
        }

    custom_families: list[tuple[str, int | None]] = []
    for spec, device in (
        (stt_spec, stt_device),
        (tts_spec, tts_device),
    ):
        if spec is None:
            continue
        if getattr(spec, "runtime", None) != "custom-harness":
            continue
        fam = str(getattr(spec, "family", "") or "")
        if not fam or fam in services:
            continue
        desc = None
        try:
            desc = describe_family(fam)
        except Exception:
            desc = None
        if desc is None:
            serving = getattr(spec, "serving", None)
            if serving is None:
                continue
            image = getattr(serving, "image", "")
            try:
                host = _ports.host_port(fam)
            except ValueError:
                host = getattr(serving, "host_port", None)
            container = getattr(serving, "container_port", None)
            env_defaults = dict(getattr(serving, "env_defaults", {}) or {})
            gpu_class = str(getattr(serving, "gpu_class", "cpu") or "cpu")
        else:
            image = desc.image
            try:
                host = _ports.host_port(fam)
            except ValueError:
                host = desc.host_port
            container = desc.container_port
            env_defaults = dict(desc.env_defaults or {})
            gpu_class = str(desc.gpu_class or "cpu")

        ports: list[str] = []
        if host is not None and container is not None:
            ports = [f"{host}:{container}"]

        norm = _norm_device(device)
        # Start from catalog defaults, apply device-specific overrides, then
        # cache env. Device mapping wins over stale CUDA defaults so a CPU
        # selection never inherits e.g. QWEN_ASR_DEVICE=cuda.
        env = dict(env_defaults)
        env.update(_device_env(fam, norm, getattr(spec, "id", None)))
        env.update(_cache.cache_env())
        if fam in {"cohere-transcribe", "pocket-tts"}:
            # Resolve credentials when Compose runs, not in the generated file.
            env["HF_TOKEN"] = "${HF_TOKEN:-${HUGGING_FACE_HUB_TOKEN:-}}"

        try:
            from factory.services.gpu import EXCLUSIVE_GPU as _EXCLUSIVE_GPU
        except Exception:
            _EXCLUSIVE_GPU = frozenset()

        cache_src = _cache.cache_source()
        svc: dict = {
            "image": image,
            "ports": ports,
            "environment": env,
            "volumes": [f"{cache_src}:/cache/huggingface"],
        }
        dockerfile = f"engines/{fam}/Dockerfile"
        if (Path(__file__).resolve().parent.parent / dockerfile).is_file():
            # Paths are relative to deploy/compose.yaml (the first -f file).
            svc["build"] = {"context": "..", "dockerfile": dockerfile}
            if fam == "cohere-transcribe":
                svc["image"] = "voxstack-cohere-transcribe:local"
        if norm == "cuda" and (gpu_class == "exclusive-gpu" or fam in _EXCLUSIVE_GPU):
            svc["deploy"] = {
                "resources": {
                    "reservations": {
                        "devices": [
                            {
                                "driver": "nvidia",
                                "count": "all",
                                "capabilities": ["gpu"],
                            }
                        ]
                    }
                }
            }
        services[fam] = svc
        custom_families.append((fam, container))

    residents = {name for name in ("vllm", "vllm-tts") if name in services}
    if services and (custom_families or len(residents) < 2):
        # Wire the gateway to customs via compose DNS (not host ports:
        # inside `api`, 127.0.0.1 is the gateway itself). Replace depends_on
        # so custom-only stacks don't pull the GPU residents.
        engine_urls = {
            fam: f"http://{fam}:{port}"
            for fam, port in custom_families
            if port is not None
        }
        depends: dict = {}
        if "vllm" in residents:
            depends["vllm"] = {"condition": "service_healthy"}
        if "vllm-tts" in residents:
            depends["vllm-tts"] = {"condition": "service_started"}
        for fam, _port in custom_families:
            depends[fam] = {"condition": "service_started"}
        api: dict = {"depends_on": _Override(depends)}
        if engine_urls:
            api["environment"] = {
                "ENGINE_BASE_URLS": json.dumps(engine_urls, sort_keys=True)
            }
        # Keep MODEL in sync when STT is vLLM; when STT is custom the
        # gateway resolves via ENGINE_BASE_URLS (P1 dispatch).
        if stt_spec is not None and getattr(stt_spec, "runtime", None) == "vllm":
            api_env = dict(api.get("environment", {}))
            api_env["MODEL"] = getattr(stt_spec, "id", stt_id)
            api["environment"] = api_env
        services["api"] = api
        if "vllm" not in residents:
            services["admin"] = {"depends_on": _Override()}
            if "vllm-tts" in residents:
                services["vllm-tts"]["depends_on"] = _Override()
        for name in ("vllm", "vllm-tts"):
            if name not in residents:
                services[name] = {"profiles": [_UNSELECTED_PROFILE]}

    out: dict = {"services": services}
    if any(
        getattr(s, "runtime", None) == "custom-harness"
        for s in (stt_spec, tts_spec)
        if s is not None
    ):
        from factory import cache as _cache_mod

        if _cache_mod.is_named_volume():
            out["volumes"] = {_cache_mod.cache_source(): {}}
    return out


def _quote_str(value: str) -> str:
    if value == "":
        return '""'
    needs = False
    if value[0] in (" ", "\t"):
        needs = True
    if ":" in value or "#" in value:
        needs = True
    if value != value.strip():
        needs = True
    if "\n" in value or "\r" in value:
        needs = True
    if not needs:
        return value
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    escaped = escaped.replace("\n", "\\n").replace("\r", "\\r")
    return f'"{escaped}"'


def _scalar(value) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return repr(value)
    return _quote_str(str(value))


def dump_compose_yaml(compose: dict) -> str:
    """Dump *compose* to a minimal 2-space YAML string.

    Supports dict/list/str/int/bool/None plus :class:`_Override` (emitted
    as ``!override`` so compose replaces rather than merges). Strings
    containing ``:``, ``#`` or leading spaces are double-quoted.
    """
    lines: list[str] = []

    def emit(node, indent: int) -> None:
        pad = "  " * indent
        if isinstance(node, dict):
            for key, val in node.items():
                k = str(key)
                if isinstance(val, _Override):
                    if val == {}:
                        lines.append(f"{pad}{k}: !override {{}}")
                    else:
                        lines.append(f"{pad}{k}: !override")
                        emit(dict(val), indent + 1)
                elif isinstance(val, dict):
                    if val == {}:
                        lines.append(f"{pad}{k}: {{}}")
                    else:
                        lines.append(f"{pad}{k}:")
                        emit(val, indent + 1)
                elif isinstance(val, list):
                    if val == []:
                        lines.append(f"{pad}{k}: []")
                    else:
                        lines.append(f"{pad}{k}:")
                        emit(val, indent + 1)
                else:
                    lines.append(f"{pad}{k}: {_scalar(val)}")
        elif isinstance(node, list):
            for item in node:
                if isinstance(item, dict):
                    if item == {}:
                        lines.append(f"{pad}- {{}}")
                    else:
                        lines.append(f"{pad}-")
                        emit(item, indent + 1)
                elif isinstance(item, list):
                    if item == []:
                        lines.append(f"{pad}- []")
                    else:
                        lines.append(f"{pad}-")
                        emit(item, indent + 1)
                else:
                    lines.append(f"{pad}- {_scalar(item)}")
        else:  # pragma: no cover - defensive; emit is only called with dict/list nodes
            lines.append(f"{pad}{_scalar(node)}")

    emit(compose if isinstance(compose, dict) else {}, 0)
    return "\n".join(lines) + "\n"


def write_override(path, sel) -> str:
    """Build the override for *sel*, atomically write it to *path*.

    Returns ``str(path)``.
    """
    import os
    import tempfile

    compose = build_override(sel)
    text = dump_compose_yaml(compose)
    target = Path(path)
    parent = target.parent
    try:
        if str(parent) not in ("", "."):
            parent.mkdir(parents=True, exist_ok=True)
            tmp_dir = str(parent)
        else:
            tmp_dir = "."
    except Exception:
        tmp_dir = "."
    fd, tmpname = tempfile.mkstemp(dir=tmp_dir, prefix=".compose-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(tmpname, target)
    except Exception:
        with contextlib.suppress(OSError):
            os.unlink(tmpname)
        raise
    return str(target)


__all__ = [
    "model_family_for_supervisor",
    "build_override",
    "dump_compose_yaml",
    "write_override",
]
