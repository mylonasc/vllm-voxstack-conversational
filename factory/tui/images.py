"""Harness image builds (TUI backend): stdlib-only, never raises.

Starting a custom harness via ``docker run`` fails when its image was
never built. This module closes that loop: image presence probing
(``docker image inspect``) and builds
(``docker build -f engines/<family>/Dockerfile -t <tag> <repo>``)
through an injectable runner, mirroring :mod:`factory.services.docker`
style. Tags and Dockerfile paths follow the catalog
(``ServiceDescriptor.image`` + ``engines/<family>/Dockerfile``).
"""

from __future__ import annotations

import subprocess
from collections.abc import Sequence
from pathlib import Path


def _default_runner(cmd: Sequence[str]):  # type: ignore[no-untyped-def]
    return subprocess.run(list(cmd), check=True, capture_output=True, text=True)


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent.parent


def dockerfile_for(family: str, repo_root: str | Path | None = None) -> Path | None:
    """Return the repo Dockerfile for *family*, or None when absent."""
    root = Path(repo_root) if repo_root is not None else _repo_root()
    candidate = root / "engines" / family / "Dockerfile"
    try:
        return candidate if candidate.is_file() else None
    except OSError:
        return None


def image_present(tag: str | None, runner=None) -> bool | None:
    """Check a local image tag; None when docker itself is unavailable."""
    if not tag:
        return None
    run = runner if runner is not None else _default_runner
    try:
        result = run(["docker", "image", "inspect", tag])
    except FileNotFoundError:
        return None
    except Exception:
        return False
    try:
        return getattr(result, "returncode", 1) == 0
    except Exception:
        return False


def build_image(
    family: str,
    tag: str | None,
    repo_root: str | Path | None = None,
    no_cache: bool = False,
    runner=None,
    extra_args: Sequence[str] | None = None,
) -> dict:
    """Build the harness image; failures return ``{"ok": False, ...}``."""
    root = Path(repo_root) if repo_root is not None else _repo_root()
    dockerfile = dockerfile_for(family, root)
    if dockerfile is None:
        return {"ok": False, "family": family,
                "error": f"no Dockerfile for {family!r}"}
    if not tag:
        return {"ok": False, "family": family,
                "error": f"no image tag for {family!r}"}
    cmd = ["docker", "build", "-f", str(dockerfile), "-t", tag]
    if no_cache:
        cmd.append("--no-cache")
    cmd.extend(extra_args or [])
    cmd.append(str(root))
    run = runner if runner is not None else _default_runner
    try:
        result = run(cmd)
    except FileNotFoundError as exc:
        return {"ok": False, "family": family, "tag": tag,
                "error": f"docker not found: {exc}"}
    except Exception as exc:
        return {"ok": False, "family": family, "tag": tag, "error": str(exc)}
    if getattr(result, "returncode", 0) not in (0, None):
        detail = str(getattr(result, "stderr", "")
                     or getattr(result, "stdout", "")).strip()
        return {"ok": False, "family": family, "tag": tag,
                "error": detail or "docker build failed"}
    tail = str(getattr(result, "stdout", "") or "")
    return {"ok": True, "family": family, "tag": tag, "log": tail[-4000:]}


__all__ = ["dockerfile_for", "image_present", "build_image"]
