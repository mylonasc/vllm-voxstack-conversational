"""Capability-driven engine selection for the voice agent (EIFN-08).

The agent talks to the gateway, not to engines directly. At startup it
fetches ``GET /v1/models`` (extended with v0.2 capability records) and
selects voices/models from declared capabilities instead of static config.
Every lookup degrades to the operator-configured values when the gateway
is unreachable or serves no record — startup must never depend on it.
"""

from __future__ import annotations

import logging
from typing import Any

import httpx

logger = logging.getLogger(__name__)


async def fetch_engine_capabilities(
    gateway_base_url: str,
    client: httpx.AsyncClient,
    *,
    api_key: str | None = None,
    timeout: float = 10.0,
) -> dict[str, dict[str, Any]]:
    """Return ``{role: capabilities}`` for the gateway's engines.

    Roles are ``stt``/``tts`` matched from the record ``tasks``; entries
    without a record are skipped. Never raises: returns ``{}`` when the
    gateway is unreachable.
    """
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    try:
        response = await client.get(
            f"{gateway_base_url.rstrip('/')}/v1/models",
            headers=headers,
            timeout=httpx.Timeout(timeout),
        )
    except Exception as exc:
        logger.warning("Capability fetch failed: %s", exc)
        return {}
    if response.status_code != 200:
        logger.warning("Capability fetch HTTP %s", response.status_code)
        return {}
    try:
        data = response.json().get("data", [])
    except ValueError:
        return {}
    found: dict[str, dict[str, Any]] = {}
    for entry in data:
        if not isinstance(entry, dict):
            continue
        caps = entry.get("capabilities")
        if not isinstance(caps, dict):
            continue
        for task in caps.get("tasks", []):
            if task.startswith("transcribe") and "stt" not in found:
                found["stt"] = caps
            elif task == "synthesize" and "tts" not in found:
                found["tts"] = caps
    return found


def resolve_tts_voice(
    configured: str,
    catalog: list[str],
    *,
    cloning_ok: bool = False,
) -> str:
    """Pick the synthesis voice from the declared catalog.

    The configured voice wins when the catalog is unknown (empty) or lists
    it; otherwise fall back to the first catalog entry so a renamed engine
    catalog can never mute the agent. ``clone:`` references require
    ``cloning_ok``.
    """
    if not catalog:
        return configured
    known = {str(v).lower(): str(v) for v in catalog}
    hit = known.get(configured.lower())
    if hit is not None:
        return hit
    if configured.startswith("clone:") and cloning_ok:
        return configured
    fallback = catalog[0]
    logger.warning(
        "Configured voice %r not in engine catalog; falling back to %r",
        configured,
        fallback,
    )
    return fallback
