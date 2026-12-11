"""GPU arbitration (S06): stdlib-only, single shared GPU policy.

Enforces the device policy in engines/README.md ("Device policy (single
shared GPU: RTX 4090 24 GB)"):

- RESIDENT: the GPU-resident vLLM pair (voxtral STT + qwen3-tts) from the
  compose base. Starting a resident is always allowed -- they ARE the base
  pair, so a second resident starting alongside the first is fine.
- EXCLUSIVE_GPU: on-demand GPU servers that run with ``--gpus`` when
  ``device == "cuda"``. A cuda request is exclusive: denied when any
  resident is active OR any *other* exclusive family is active. Note the
  catalog marks qwen3-asr / granite-turboctc / libra-tts as cpu-capable,
  but a cuda request for them still takes the GPU, so it is exclusive.
- CPU: ``device == "cpu"`` (any family, including CPU_OK_ALWAYS members
  faster-whisper / pocket-tts) never takes the GPU and is always allowed.

Resident start while an exclusive holds the GPU is allowed in code (the
arbiter cannot force-stop containers) but returns a non-empty warning
hint: it *will* contend, so the caller should stop the on-demand GPU
first.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass

# GPU-resident vLLM pair (compose base): vllm-stt / vllm-tts.
RESIDENT = frozenset({"voxtral", "qwen3-tts"})

# On-demand GPU servers: exclusive when device == "cuda".
EXCLUSIVE_GPU = frozenset(
    {
        "cohere-transcribe",
        "nemotron-streaming",
        "qwen3-asr",
        "granite-turboctc",
        "libra-tts",
    }
)

# CPU-first families: coexist with anything (as does any device == "cpu").
CPU_OK_ALWAYS = frozenset({"faster-whisper", "pocket-tts"})

_OK = "ok"
_OVERLOADED = "engine_overloaded"


@dataclass(frozen=True)
class GpuRequest:
    """A request for GPU (or CPU) execution."""

    family: str
    device: str = "cpu"


@dataclass(frozen=True)
class GpuDecision:
    """Allow/deny verdict. ``code`` is "ok" or "engine_overloaded"."""

    allowed: bool
    code: str
    hint: str


def _norm_device(device: str | None) -> str:
    if not isinstance(device, str) or not device:
        return "cpu"
    return device.strip().lower()


def _gpu_users_only(active: dict[str, str]) -> dict[str, str]:
    """Filter an active family->device map down to real GPU holders."""
    out: dict[str, str] = {}
    for fam, dev in active.items():
        if _norm_device(dev) == "cuda" and (fam in RESIDENT or fam in EXCLUSIVE_GPU):
            out[fam] = dev
    return out


def _decide(family: str, device: str, gpu_active: dict[str, str]) -> GpuDecision:
    """Pure decision helper: no locking, ``gpu_active`` already filtered."""
    norm = _norm_device(device)

    # CPU requests never take the GPU.
    if norm != "cuda":
        return GpuDecision(
            allowed=True,
            code=_OK,
            hint=f"{family} on cpu coexists with GPU users.",
        )

    # Resident vLLM pair: always allowed; warn when an on-demand GPU holds
    # the card because the two will contend for VRAM.
    if family in RESIDENT:
        exclusive_active = sorted(f for f in gpu_active if f in EXCLUSIVE_GPU)
        if exclusive_active:
            conflicts = ", ".join(exclusive_active)
            return GpuDecision(
                allowed=True,
                code=_OK,
                hint=(
                    f"resident {family} will contend with on-demand GPU "
                    f"({conflicts} active); stop on-demand GPU first"
                ),
            )
        return GpuDecision(allowed=True, code=_OK, hint="")

    # On-demand GPU: exclusive. Denied when any resident is active OR any
    # *other* exclusive family is active. Re-acquiring the same family is
    # idempotent (already holds the GPU).
    if family in EXCLUSIVE_GPU:
        conflicts = sorted(f for f in gpu_active if f != family)
        if conflicts:
            names = ", ".join(conflicts)
            return GpuDecision(
                allowed=False,
                code=_OVERLOADED,
                hint=(
                    f"GPU busy ({names} active); cannot start {family} on cuda: "
                    f"stop resident vLLM pair (unload) or stop {names}, "
                    f"or retry {family} with --device cpu"
                ),
            )
        return GpuDecision(allowed=True, code=_OK, hint="")

    # Unknown / cpu-class families never take the GPU even with
    # device == "cuda" (docker_run_args adds no --gpus for them).
    return GpuDecision(
        allowed=True,
        code=_OK,
        hint=f"{family} does not require the GPU; coexists.",
    )


class GpuArbiter:
    """Thread-safe GPU arbitration via a ``threading.Lock``."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._gpu_users: dict[str, str] = {}

    def active_snapshot(self) -> dict[str, str]:
        """Return a copy of the internal running-GPU-users map."""
        with self._lock:
            return dict(self._gpu_users)

    def can_start(
        self,
        family: str,
        device: str = "cpu",
        active: dict[str, str] | None = None,
    ) -> GpuDecision:
        """Decide without reserving.

        ``active`` maps family -> device for running GPU users. When None
        the arbiter's internal reservation map is used.
        """
        if active is None:
            with self._lock:
                gpu_active = _gpu_users_only(self._gpu_users)
        else:
            gpu_active = _gpu_users_only(active)
        return _decide(family, device, gpu_active)

    def acquire(self, family: str, device: str = "cpu") -> GpuDecision:
        """Atomically check + reserve the GPU; deny leaves state unchanged."""
        with self._lock:
            gpu_active = _gpu_users_only(self._gpu_users)
            decision = _decide(family, device, gpu_active)
            if not decision.allowed:
                return decision
            # Only real GPU holders occupy the map; CPU requests coexist
            # without a reservation.
            if _norm_device(device) == "cuda" and (
                family in RESIDENT or family in EXCLUSIVE_GPU
            ):
                self._gpu_users[family] = device
            return decision

    def release(self, family: str) -> None:
        """Release a reservation; no-op when the family holds nothing."""
        with self._lock:
            self._gpu_users.pop(family, None)


__all__ = [
    "RESIDENT",
    "EXCLUSIVE_GPU",
    "CPU_OK_ALWAYS",
    "GpuRequest",
    "GpuDecision",
    "GpuArbiter",
]
