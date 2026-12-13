"""Resolve engine launch settings independently of the deployment tool."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from .spec import ModelSpec

Device = Literal["cpu", "cuda"]
_GPU_ONLY = {"cohere-transcribe"}
_DEVICE_ENV = {
    "faster-whisper": {"cpu": {"WHISPER_DEVICE": "cpu", "WHISPER_COMPUTE_TYPE": "int8"}},
    "pocket-tts": {"cpu": {"POCKET_DEVICE": "cpu"}},
    "granite-turboctc": {
        "cpu": {"GRANITE_DEVICE": "cpu", "GRANITE_DTYPE": "float32"},
        "cuda": {"GRANITE_DEVICE": "cuda", "GRANITE_DTYPE": "float16"},
    },
    "qwen3-asr": {
        "cpu": {"QWEN_ASR_DEVICE": "cpu", "QWEN_ASR_DTYPE": "float32"},
        "cuda": {"QWEN_ASR_DEVICE": "cuda", "QWEN_ASR_DTYPE": "bfloat16"},
    },
    "nemotron-streaming": {
        "cpu": {"NEMOTRON_DEVICE": "cpu"}, "cuda": {"NEMOTRON_DEVICE": "cuda"},
    },
    "kyutai-stt": {
        "cpu": {"KYUTAI_DEVICE": "cpu", "KYUTAI_DTYPE": "float32"},
        "cuda": {"KYUTAI_DEVICE": "cuda", "KYUTAI_DTYPE": "bfloat16"},
    },
    "libra-tts": {"cpu": {"LIBRA_BACKEND": "onnx"}, "cuda": {"LIBRA_BACKEND": "cuda"}},
    "cohere-transcribe": {"cuda": {}},
}
CUDA_CUSTOM_FAMILIES = frozenset(
    family for family, modes in _DEVICE_ENV.items() if "cuda" in modes
)


def resolve_device(spec: ModelSpec, requested: str = "auto") -> Device:
    """Choose a supported device; never reinterpret an explicit CPU/CUDA request."""
    gpu_only = spec.runtime in {"vllm", "vllm-omni"} or spec.family in _GPU_ONLY
    supported = (
        {"cuda"} if gpu_only else _DEVICE_ENV.get(spec.family, {"cpu": {}}).keys()
    )
    device = requested.strip().lower() if isinstance(requested, str) else requested
    if device == "auto":
        return "cuda" if gpu_only else "cpu"
    if device == "cpu" and "cpu" in supported:
        return "cpu"
    if device == "cuda" and "cuda" in supported:
        return "cuda"
    raise ValueError(
        f"{spec.family} does not support device {requested!r}; use {', '.join(sorted(supported))}"
    )


def readiness_path(family: str) -> str:
    """Cohere uses an upstream vLLM image rather than the custom harness."""
    return "/v1/models" if family == "cohere-transcribe" else "/ready"


@dataclass(frozen=True)
class CustomLaunch:
    model_id: str
    family: str
    device: Device
    image: str
    dockerfile: str | None
    env: dict[str, str]
    ready_path: str
    needs_hf_token: bool


def resolve_custom_launch(spec: ModelSpec, requested: str = "auto") -> CustomLaunch:
    """Return the exact launch recipe for one catalog model."""
    if spec.runtime != "custom-harness" or spec.serving is None:
        raise ValueError(f"{spec.id!r} has no custom launch recipe")
    family = spec.family
    device = resolve_device(spec, requested)
    env = {**spec.serving.env_defaults, **_DEVICE_ENV.get(family, {}).get(device, {})}
    if family == "qwen3-asr":
        env["QWEN_ASR_MODEL_ID"] = spec.id
    if family == "kyutai-stt":
        env["KYUTAI_MODEL_ID"] = spec.id
    dockerfile = f"engines/{family}/Dockerfile"
    return CustomLaunch(
        model_id=spec.id,
        family=family,
        device=device,
        image="voxstack-cohere-transcribe:local" if family == "cohere-transcribe" else spec.serving.image,
        dockerfile=dockerfile if (Path(__file__).resolve().parent.parent / dockerfile).is_file() else None,
        env=env,
        ready_path=readiness_path(family),
        needs_hf_token=family in {"cohere-transcribe", "pocket-tts"},
    )
