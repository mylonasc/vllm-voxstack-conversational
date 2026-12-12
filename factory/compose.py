"""Compose override generation (S09): stdlib-only.

Builds a minimal ``docker compose -f deploy/compose.yaml -f override.yaml``
override from a :class:`factory.controller.Selection`. No yaml library, no
docker calls, no model loads: pure dict + minimal YAML emitter.
"""

from __future__ import annotations

import contextlib
from pathlib import Path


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
      ``gpu_class == "exclusive-gpu"``.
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
        env = dict(env_defaults)
        env.update(_cache.cache_env())

        cache_src = _cache.cache_source()
        svc: dict = {
            "image": image,
            "ports": ports,
            "environment": env,
            "volumes": [f"{cache_src}:/cache/huggingface"],
        }
        if norm == "cuda" and gpu_class == "exclusive-gpu":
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

    Supports dict/list/str/int/bool/None. Strings containing ``:``,
    ``#`` or leading spaces are double-quoted.
    """
    lines: list[str] = []

    def emit(node, indent: int) -> None:
        pad = "  " * indent
        if isinstance(node, dict):
            for key, val in node.items():
                k = str(key)
                if isinstance(val, dict):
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
