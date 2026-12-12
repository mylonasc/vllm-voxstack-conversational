"""Factory public API (S08: full surface).

Re-exports the read-only catalog, capability compat, runtime drivers,
service descriptors/managers, GPU arbitration, desired-state persistence,
controller (validate/plan/apply), and the merged live selection. All
submodules are stdlib-only with no import-time side effects.
"""

from .active import active
from .admin_bridge import admin_load_to_actions, admin_load_to_selection
from .cache import (
    cache_env,
    cache_mount_args,
    cache_source,
    is_named_volume,
)
from .catalog import get_model, list_models
from .compat import (
    effective_capabilities,
    merge_capabilities,
    validate_language,
    validate_voice,
)
from .compose import build_override, dump_compose_yaml, write_override
from .controller import (
    Action,
    FakeBackend,
    Selection,
    apply_selection,
    plan,
    validate,
)
from .ports import (
    canonical_container_port,
    canonical_host_port,
    engine_url,
    host_port,
)
from .runtimes import get_driver
from .services.descriptor import describe_family, docker_run_args, list_services
from .services.docker import DockerServiceManager
from .services.gpu import GpuArbiter
from .services.manager import FakeServiceManager
from .services.state import DesiredState, load_state, save_state
from .spec import GpuClass, ModelSpec, Role, Runtime, ServingSpec

__all__ = [
    "Action",
    "DesiredState",
    "DockerServiceManager",
    "FakeBackend",
    "FakeServiceManager",
    "GpuArbiter",
    "GpuClass",
    "ModelSpec",
    "Role",
    "Runtime",
    "Selection",
    "ServingSpec",
    "active",
    "admin_load_to_actions",
    "admin_load_to_selection",
    "apply_selection",
    "build_override",
    "cache_env",
    "cache_mount_args",
    "cache_source",
    "canonical_container_port",
    "canonical_host_port",
    "describe_family",
    "docker_run_args",
    "dump_compose_yaml",
    "effective_capabilities",
    "engine_url",
    "get_driver",
    "get_model",
    "host_port",
    "is_named_volume",
    "list_models",
    "list_services",
    "load_state",
    "merge_capabilities",
    "plan",
    "save_state",
    "validate",
    "validate_language",
    "validate_voice",
    "write_override",
]
