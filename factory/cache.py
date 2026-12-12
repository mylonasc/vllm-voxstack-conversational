"""Shared model-weight cache (top-level configurable).

All custom engines download weights through the Hugging Face hub (directly
or via ``faster-whisper`` / ``transformers`` / ``pocket-tts``), which honors
``HF_HOME``. Mounting one common cache into every engine container means a
re-run never re-downloads::

    VOXSTACK_HF_CACHE=voxstack-hf-cache   # default: named docker volume
    VOXSTACK_HF_CACHE=/mnt/big/hf-cache  # alternative: host directory bind

The vLLM pair keeps its compose ``hf-cache`` volume (already warm); this
reference covers the custom-harness engines started by ``factory``.
"""

from __future__ import annotations

import os

ENV_NAME = "VOXSTACK_HF_CACHE"
DEFAULT_VOLUME = "voxstack-hf-cache"
CONTAINER_DIR = "/cache/huggingface"


def cache_source() -> str:
    """Configured cache reference: volume name or host path (never blank)."""
    raw = os.environ.get(ENV_NAME, "").strip()
    return raw or DEFAULT_VOLUME


def is_named_volume(source: str | None = None) -> bool:
    """True when the reference is a docker volume name (not a host path)."""
    src = (source if source is not None else cache_source()).strip()
    return bool(src) and "/" not in src and not src.startswith(".")


def cache_mount_args(source: str | None = None) -> list[str]:
    """``docker -v`` argv mounting the shared cache at ``HF_HOME``."""
    return ["-v", f"{source or cache_source()}:{CONTAINER_DIR}"]


def cache_env() -> dict[str, str]:
    """Env pointing hub clients at the mounted cache (also passed ``-e``)."""
    return {"HF_HOME": CONTAINER_DIR, "HF_HUB_CACHE": f"{CONTAINER_DIR}/hub"}


__all__ = [
    "CONTAINER_DIR",
    "DEFAULT_VOLUME",
    "ENV_NAME",
    "cache_env",
    "cache_mount_args",
    "cache_source",
    "is_named_volume",
]
