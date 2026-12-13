"""Factory runtime drivers (S03): supervisor-backed vLLM command builders.

Thin adapters over :mod:`apps.supervisor.vllm_supervisor` (stdlib-only). Drivers own
per-runtime defaults and translate ``(ModelSpec, overrides)`` into
``LoadOptions``; all CLI flags come from ``apps.supervisor.build_command`` so the
factory can never drift from the supervisor's golden commands.

``apps.supervisor`` is imported lazily inside driver methods so ``import
factory`` stays stdlib-only and works in images that do not ship the
supervisor (e.g. custom-harness-only plans).
"""

from __future__ import annotations

from typing import Any, Protocol

from .spec import ModelSpec

_VOXTRAL_FAMILIES = {"voxtral", "mistral", "stt", "asr"}
_QWEN_FAMILIES = {"qwen3-tts", "qwen-tts", "qwen3tts", "qwen", "tts"}

_VLLM_DEFAULTS: dict[str, Any] = {
    "max_model_len": 8192,
    "kv_cache_memory_bytes": 0,
    "gpu_memory_utilization": 0.60,
    "compilation_config": {"cudagraph_mode": "PIECEWISE"},
}

_VLLM_OMNI_DEFAULTS: dict[str, Any] = {
    "max_model_len": 4096,
    "kv_cache_memory_bytes": 1073741824,
    "gpu_memory_utilization": 0.18,
    "compilation_config": None,
}


class RuntimeDriver(Protocol):
    """Per-runtime command builder backed by the supervisor."""

    name: str

    def validate(self, spec: ModelSpec) -> list[str]:
        """Return error strings when *spec* is not servable by this driver."""
        ...

    def build_command(
        self, spec: ModelSpec, overrides: dict | None = None
    ) -> list[str]:
        """Build the ``vllm serve`` argv for *spec* (port 8000)."""
        ...

    def supervisor_payload(
        self, spec: ModelSpec, overrides: dict | None = None
    ) -> dict:
        """Return the ``LoadOptions.as_dict()`` payload for *spec*."""
        ...


def _family_key(family: str | None) -> str:
    return (family or "").strip().lower().replace("_", "-")


def _merge(defaults: dict[str, Any], overrides: dict | None) -> dict[str, Any]:
    ov = dict(overrides or {})
    compilation = ov.get("compilation_config", defaults["compilation_config"])
    if isinstance(compilation, dict):
        compilation = dict(compilation)
    extra = ov.get("extra_args", [])
    return {
        "max_model_len": ov.get("max_model_len", defaults["max_model_len"]),
        "kv_cache_memory_bytes": ov.get(
            "kv_cache_memory_bytes", defaults["kv_cache_memory_bytes"]
        ),
        "gpu_memory_utilization": ov.get(
            "gpu_memory_utilization", defaults["gpu_memory_utilization"]
        ),
        "compilation_config": compilation,
        "extra_args": list(extra or []),
    }


def _supervisor():
    """Import supervisor lazily so ``import factory`` stays stdlib-only."""
    from apps.supervisor import vllm_supervisor as sup

    return sup


class VllmDriver:
    """Driver for ``runtime="vllm"`` (Voxtral streaming-ASR family)."""

    name = "vllm"

    def validate(self, spec: ModelSpec) -> list[str]:
        errors: list[str] = []
        if spec.runtime != "vllm":
            errors.append(
                f"runtime mismatch: driver 'vllm' cannot serve runtime {spec.runtime!r}"
            )
        if _family_key(spec.family) not in _VOXTRAL_FAMILIES:
            errors.append(
                "family mismatch: driver 'vllm' expects a voxtral family,"
                f" got {spec.family!r}"
            )
        return errors

    def _options(self, spec: ModelSpec, overrides: dict | None = None):
        merged = _merge(_VLLM_DEFAULTS, overrides)
        sup = _supervisor()
        return sup.LoadOptions(
            model=spec.id,
            model_family="voxtral",
            max_model_len=merged["max_model_len"],
            kv_cache_memory_bytes=merged["kv_cache_memory_bytes"],
            gpu_memory_utilization=merged["gpu_memory_utilization"],
            compilation_config=merged["compilation_config"],
            extra_args=merged["extra_args"],
        )

    def build_command(
        self, spec: ModelSpec, overrides: dict | None = None
    ) -> list[str]:
        return _supervisor().build_command(self._options(spec, overrides), port=8000)

    def supervisor_payload(
        self, spec: ModelSpec, overrides: dict | None = None
    ) -> dict:
        return self._options(spec, overrides).as_dict()


class VllmOmniDriver:
    """Driver for ``runtime="vllm-omni"`` (Qwen3-TTS via vLLM-Omni)."""

    name = "vllm-omni"

    def validate(self, spec: ModelSpec) -> list[str]:
        errors: list[str] = []
        if spec.runtime != "vllm-omni":
            errors.append(
                "runtime mismatch: driver 'vllm-omni' cannot serve"
                f" runtime {spec.runtime!r}"
            )
        if _family_key(spec.family) not in _QWEN_FAMILIES:
            errors.append(
                "family mismatch: driver 'vllm-omni' expects a qwen3-tts family,"
                f" got {spec.family!r}"
            )
        return errors

    def _options(self, spec: ModelSpec, overrides: dict | None = None):
        merged = _merge(_VLLM_OMNI_DEFAULTS, overrides)
        sup = _supervisor()
        return sup.LoadOptions(
            model=spec.id,
            model_family="qwen3-tts",
            max_model_len=merged["max_model_len"],
            kv_cache_memory_bytes=merged["kv_cache_memory_bytes"],
            gpu_memory_utilization=merged["gpu_memory_utilization"],
            compilation_config=merged["compilation_config"],
            extra_args=merged["extra_args"],
        )

    def build_command(
        self, spec: ModelSpec, overrides: dict | None = None
    ) -> list[str]:
        # All --omni / --trust-remote-code / --deploy-config flags come from
        # the supervisor; never reimplemented here.
        return _supervisor().build_command(self._options(spec, overrides), port=8000)

    def supervisor_payload(
        self, spec: ModelSpec, overrides: dict | None = None
    ) -> dict:
        return self._options(spec, overrides).as_dict()


def get_driver(spec_or_runtime: str | ModelSpec) -> RuntimeDriver:
    """Return the driver for a runtime string or a :class:`ModelSpec`.

    Raises:
        ValueError: for ``custom-harness`` / ``external-api`` (later slices)
            and any other unknown runtime.
    """
    runtime = (
        spec_or_runtime.runtime
        if isinstance(spec_or_runtime, ModelSpec)
        else str(spec_or_runtime)
    )
    if runtime == "vllm":
        return VllmDriver()
    if runtime == "vllm-omni":
        return VllmOmniDriver()
    raise ValueError(
        f"no runtime driver for {runtime!r}"
        " (custom-harness/external-api handled in later slices)"
    )
