"""Voice catalog lookup for the gateway binding the agent calls."""

from __future__ import annotations

import logging
from typing import Any
from urllib.parse import urlsplit

import httpx

from .config import AgentSettings

logger = logging.getLogger(__name__)


async def active_tts_capabilities(settings: AgentSettings, client: httpx.AsyncClient) -> dict[str, Any]:
    """Look up capabilities for the same gateway binding the agent calls."""
    engine = None
    if settings.tts_url_override and settings.tts_url_override.strip():
        base, target = urlsplit(settings.gateway_base_url), urlsplit(settings.tts_url)
        if (base.netloc, base.scheme) != (target.netloc, target.scheme):
            return {}  # never use unrelated gateway metadata for an external URL
        speech_path = "/v1/audio/speech"
        if target.path != base.path + speech_path:
            prefix = base.path + "/engines/"
            if not target.path.startswith(prefix) or not target.path.endswith(speech_path):
                return {}
            engine = target.path[len(prefix):-len(speech_path)]
            if not engine or "/" in engine:
                return {}
    headers = {"Authorization": f"Bearer {settings.gateway_api_key}"} if settings.gateway_api_key else {}
    try:
        response = await client.get(settings.gateway_base_url + "/engines", headers=headers, timeout=5)
        response.raise_for_status()
        inventory = response.json()
    except (httpx.HTTPError, ValueError):
        return {}
    entries = inventory.get("data", []) if isinstance(inventory, dict) else []
    if not isinstance(entries, list):
        return {}
    for row in entries:
        if not isinstance(row, dict) or row.get("role") != "tts" or row.get("status") != "ready":
            continue
        if (row.get("id") == engine if engine is not None else row.get("default") is True) and (
            not settings.tts_model or row.get("model") == settings.tts_model
        ):
            caps = row.get("capabilities")
            return caps if isinstance(caps, dict) else {}
    return {}


def select_default_voice(settings: AgentSettings, catalog: list[str]) -> str | None:
    """Preserve an explicitly configured voice, or use the active engine default."""
    configured = settings.tts_voice.strip()
    if not catalog:
        return configured or "ryan"
    matched = next((voice for voice in catalog if voice.casefold() == configured.casefold()), None)
    if configured and "tts_voice" in settings.model_fields_set:
        return matched
    return catalog[0]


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
