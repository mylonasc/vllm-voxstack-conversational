"""Service descriptors (S04): stdlib-only, no docker import.

One ServiceDescriptor per deployable family, derived from
factory.catalog.list_models() (which already merges capability.json and
engines/ports.py). URLs follow the harness surface (/health, /ready,
/v1/models) on 127.0.0.1:<host_port>.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .. import cache as _cache
from .. import ports as _ports
from ..catalog import list_models
from ..spec import GpuClass


def _urls(host_port: int | None) -> tuple[str | None, str | None, str | None]:
    if host_port is None:
        return None, None, None
    base = f"http://127.0.0.1:{host_port}"
    return f"{base}/health", f"{base}/ready", f"{base}/v1/models"


@dataclass(frozen=True)
class ServiceDescriptor:
    """Deployable unit: one family (image + ports + policy + URLs)."""

    family: str
    image: str
    host_port: int | None
    container_port: int | None
    gpu_class: GpuClass = "cpu"
    concurrency: str = "shared-server"
    env_defaults: dict[str, str] = field(default_factory=dict)
    health_url: str | None = None
    ready_url: str | None = None
    models_url: str | None = None

    def __post_init__(self) -> None:
        # Derive URLs from host_port when the caller did not set them.
        if (
            self.health_url is None
            and self.ready_url is None
            and self.models_url is None
        ):
            health, ready, models = _urls(self.host_port)
            object.__setattr__(self, "health_url", health)
            object.__setattr__(self, "ready_url", ready)
            object.__setattr__(self, "models_url", models)


def describe_family(family: str) -> ServiceDescriptor | None:
    """Return the descriptor for one serving family, or None when unknown.

    Dedupes catalog entries sharing the family; prefers a
    gateway_compatible entry for image/ports. gpu_class comes from
    serving.gpu_class; concurrency prefers capabilities["concurrency"]
    then serving.concurrency.
    """
    entries = [
        m for m in list_models() if m.serving is not None and m.serving.family == family
    ]
    if not entries:
        return None
    compatible = [m for m in entries if m.gateway_compatible]
    preferred = compatible[0] if compatible else entries[0]
    serving = preferred.serving
    assert serving is not None  # narrowed by the filter above
    concurrency: str = serving.concurrency
    caps = preferred.capabilities
    if isinstance(caps, dict):
        raw = caps.get("concurrency")
        if isinstance(raw, str) and raw:
            concurrency = raw
    # Effective host port: VOXSTACK_PORT_<FAMILY> wins over the registry so a
    # host-level conflict (e.g. another service on 8007) never blocks a run.
    try:
        host = _ports.host_port(serving.family)
    except ValueError:
        host = serving.host_port
    health_url, ready_url, models_url = _urls(host)
    return ServiceDescriptor(
        family=serving.family,
        image=serving.image,
        host_port=host,
        container_port=serving.container_port,
        gpu_class=serving.gpu_class,
        concurrency=concurrency,
        env_defaults=dict(serving.env_defaults or {}),
        health_url=health_url,
        ready_url=ready_url,
        models_url=models_url,
    )


def list_services() -> list[ServiceDescriptor]:
    """Return one descriptor per distinct serving family, sorted by family."""
    families = sorted(
        {m.serving.family for m in list_models() if m.serving is not None}
    )
    out: list[ServiceDescriptor] = []
    for fam in families:
        desc = describe_family(fam)
        if desc is not None:
            out.append(desc)
    return out


def docker_run_args(
    desc: ServiceDescriptor,
    *,
    device: str = "cpu",
    name_prefix: str = "voxstack-",
    extra_env: dict[str, str] | None = None,
    hf_cache: str | None = None,
) -> list[str]:
    """Build a `docker run` argv for a descriptor (no docker import needed).

    ``hf_cache`` selects the shared weight-cache reference (volume name or
    host path); the default follows ``VOXSTACK_HF_CACHE`` so re-runs reuse
    already-downloaded weights. ``HF_HOME``/``HF_HUB_CACHE`` are always
    exported so hub clients honor the mount even in images that do not set
    them (e.g. pocket-tts).
    """
    args = ["docker", "run", "--rm", "--name", f"{name_prefix}{desc.family}"]
    if desc.host_port is not None and desc.container_port is not None:
        args += ["-p", f"{desc.host_port}:{desc.container_port}"]
    try:
        from .gpu import EXCLUSIVE_GPU as _EXCLUSIVE_GPU
    except Exception:
        _EXCLUSIVE_GPU = frozenset()
    if device == "cuda" and (
        desc.gpu_class in ("resident", "exclusive-gpu")
        or desc.family in _EXCLUSIVE_GPU
    ):
        args += ["--gpus", "all"]
    args += _cache.cache_mount_args(hf_cache or _cache.cache_source())
    merged: dict[str, str] = dict(desc.env_defaults or {})
    merged.update(_cache.cache_env())
    if extra_env:
        for key, value in extra_env.items():
            merged[str(key)] = str(value)
    for key in sorted(merged):
        args += ["-e", f"{key}={merged[key]}"]
    args.append(desc.image)
    return args


__all__ = ["ServiceDescriptor", "describe_family", "list_services", "docker_run_args"]
