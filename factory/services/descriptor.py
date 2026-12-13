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
from ..catalog import get_model, list_models
from ..launch import readiness_path, resolve_custom_launch
from ..spec import GpuClass, ModelSpec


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


def _family_model(family: str) -> ModelSpec | None:
    entries = [
        m for m in list_models() if m.serving is not None and m.serving.family == family
    ]
    if not entries:
        return None
    compatible = [m for m in entries if m.gateway_compatible]
    return compatible[0] if compatible else entries[0]


def describe_family(family: str) -> ServiceDescriptor | None:
    """Return the descriptor for a serving family, preferring a gateway-compatible model."""
    preferred = _family_model(family)
    if preferred is None:
        return None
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
    if ready_url is not None:
        path = readiness_path(family)
        ready_url = ready_url.removesuffix("/ready") + path
        if path == "/v1/models":
            health_url = ready_url
    return ServiceDescriptor(
        family=serving.family,
        image=(resolve_custom_launch(preferred).image
               if preferred.runtime == "custom-harness" else serving.image),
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
    device: str = "auto",
    model_id: str | None = None,
    name_prefix: str = "voxstack-",
    extra_env: dict[str, str] | None = None,
    hf_cache: str | None = None,
) -> list[str]:
    """Build a `docker run` argv for a custom catalog model.

    Pass ``model_id`` to select an exact variant; family-only runs use
    the preferred catalog entry. Resident models use Compose instead.

    ``hf_cache`` selects the shared weight-cache reference (volume name or
    host path); the default follows ``VOXSTACK_HF_CACHE`` so re-runs reuse
    already-downloaded weights. ``HF_HOME``/``HF_HUB_CACHE`` are always
    exported so hub clients honor the mount even in images that do not set
    them (e.g. pocket-tts).
    """
    spec = _family_model(desc.family) if model_id is None else get_model(model_id)
    if spec is None or spec.family != desc.family:
        raise ValueError(f"no model {model_id!r} for {desc.family}")
    launch = resolve_custom_launch(spec, device)
    args = ["docker", "run", "--rm", "--name", f"{name_prefix}{desc.family}"]
    if desc.host_port is not None and desc.container_port is not None:
        args += ["-p", f"{desc.host_port}:{desc.container_port}"]
    if launch.device == "cuda":
        args += ["--gpus", "all"]
    args += _cache.cache_mount_args(hf_cache or _cache.cache_source())
    merged = {**launch.env, **_cache.cache_env()}
    if extra_env:
        for key, value in extra_env.items():
            # Family-only diagnostic runs can still override the Whisper size.
            ad_hoc_size = model_id is None and key == "WHISPER_MODEL_SIZE"
            if (not ad_hoc_size and key in launch.env and key != "LIBRA_THREADS"
                    and value != launch.env[key]):
                raise ValueError(f"{key} conflicts with the resolved launch settings")
            merged[str(key)] = str(value)
    if launch.needs_hf_token and "HF_TOKEN" not in merged:
        args += ["-e", "HF_TOKEN"]
    for key in sorted(merged):
        args += ["-e", f"{key}={merged[key]}"]
    args.append(launch.image)
    return args


__all__ = ["ServiceDescriptor", "describe_family", "list_services", "docker_run_args"]
