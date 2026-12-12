"""Re-export the service-layer surface (S04)."""

from .descriptor import (
    ServiceDescriptor,
    describe_family,
    docker_run_args,
    list_services,
)
from .docker import DockerServiceManager
from .gpu import GpuArbiter, GpuDecision, GpuRequest
from .manager import FakeServiceManager, ServiceManager
from .state import DesiredState, load_state, save_state

__all__ = [
    "ServiceDescriptor",
    "describe_family",
    "list_services",
    "docker_run_args",
    "DockerServiceManager",
    "GpuArbiter",
    "GpuRequest",
    "GpuDecision",
    "ServiceManager",
    "FakeServiceManager",
    "DesiredState",
    "save_state",
    "load_state",
]
