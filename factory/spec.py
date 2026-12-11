"""Factory spec types (S01): stdlib-only, no gateway imports.

ModelSpec is the unit of selection; ServiceSpec is the unit of
orchestration (one deployable family). Both are frozen dataclasses so
plans can be compared / hashed in tests.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

Role = Literal["stt", "tts", "llm"]
Runtime = Literal["vllm", "vllm-omni", "custom-harness", "external-api"]
GpuClass = Literal["resident", "exclusive-gpu", "cpu"]


@dataclass(frozen=True)
class ServingSpec:
    """How one family is served locally."""

    family: str
    image: str
    host_port: int | None
    container_port: int | None
    # Device policy class from engines/README.md: resident vLLM pair,
    # exclusive on-demand GPU, or cpu-first.
    gpu_class: GpuClass = "cpu"
    concurrency: str = "shared-server"
    # ENV defaults parsed from engines/<family>/Dockerfile (informational).
    env_defaults: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class ModelSpec:
    """One selectable model checkpoint."""

    id: str  # canonical selection id (HF id where available)
    role: Role
    runtime: Runtime
    family: str
    params: str = "unknown"
    size_gb: float | None = None
    license: str = ""
    languages: tuple[str, ...] = ()
    voices: tuple[str, ...] = ()
    streaming: bool = False
    gateway_compatible: bool = True
    recommended: bool = False
    notes: str = ""
    # Raw v0.2 capability record dict (engines/*/capability.json shape).
    capabilities: dict = field(default_factory=dict)
    capability_id: str = ""
    serving: ServingSpec | None = None
