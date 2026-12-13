"""Voice catalog lookup for the gateway binding the agent calls."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

import httpx

from .config import AgentSettings

logger = logging.getLogger(__name__)


async def fetch_inventory(settings: AgentSettings, client: httpx.AsyncClient) -> list[dict[str, Any]]:
    headers = {"Authorization": f"Bearer {settings.gateway_api_key}"} if settings.gateway_api_key else {}
    try:
        response = await client.get(settings.gateway_base_url + "/engines", headers=headers, timeout=5)
        response.raise_for_status()
        payload = response.json()
        rows = payload.get("data") if isinstance(payload, dict) else None
        if isinstance(rows, list):
            return [row for row in rows if isinstance(row, dict)]
    except (httpx.HTTPError, ValueError):
        pass
    raise RuntimeError("Gateway engine inventory is unavailable")


def _strings(value: object) -> list[str]:
    return [item for item in value if isinstance(item, str) and item] if isinstance(value, list) else []


def speech_options(settings: AgentSettings, rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Project observed readiness into the segmented STT / buffered TTS profile."""
    options: dict[str, list[dict[str, Any]]] = {"stt": [], "tts": []}
    for row in rows:
        role = row.get("role")
        if role not in ("stt", "tts") or row.get("status") != "ready":
            continue
        model = row.get("model")
        engine = row.get("id")
        pin = settings.stt_model if role == "stt" else settings.tts_model
        if not isinstance(engine, str) or not engine or not isinstance(model, str) or not model or (pin and model != pin):
            continue
        caps = row.get("capabilities")
        task = "transcribe-batch" if role == "stt" else "synthesize"
        if not isinstance(caps, dict) or task not in _strings(caps.get("tasks")):
            continue
        languages = _strings(caps.get("languages"))
        voices = _strings(caps.get("voices")) if role == "tts" else []
        language = row.get("default_language")
        configured = settings.stt_language if role == "stt" else settings.tts_language
        if configured and (not languages or configured in languages):
            language = configured
        options[role].append({
            "id": engine, "model": model, "default": row.get("default") is True,
            "languages": languages, "default_language": language if isinstance(language, str) else None,
            "voices": voices, "default_voice": select_default_voice(settings, voices) if voices else None,
        })
    return options


@dataclass(frozen=True)
class SpeechTarget:
    engine: str | None
    model: str | None
    language: str | None


@dataclass(frozen=True)
class SessionSpeech:
    stt: SpeechTarget
    tts: SpeechTarget
    voice: str | None


def fixed_endpoints(settings: AgentSettings) -> dict[str, bool]:
    return {"stt": bool((settings.stt_url_override or "").strip()),
            "tts": bool((settings.tts_url_override or "").strip())}


def select_session_speech(
    settings: AgentSettings,
    options: dict[str, list[dict[str, Any]]],
    *,
    stt_engine: str | None = None,
    stt_model: str | None = None,
    stt_language: str | None = None,
    tts_engine: str | None = None,
    tts_model: str | None = None,
    tts_language: str | None = None,
    voice: str | None = None,
) -> SessionSpeech:
    def target(role: str, engine: str | None, model: str | None, language: str | None) -> tuple[SpeechTarget, list[str]]:
        override = settings.stt_url_override if role == "stt" else settings.tts_url_override
        configured_model = settings.stt_model if role == "stt" else settings.tts_model
        if override and override.strip():
            if engine or model or language:
                raise ValueError(f"{role.upper()} endpoint is fixed by the operator")
            configured_language = settings.stt_language if role == "stt" else settings.tts_language
            return SpeechTarget(None, configured_model, configured_language), []
        row = next((item for item in options[role]
                    if (item["id"] == engine if engine is not None else item["default"])), None)
        if row is None:
            raise ValueError(f"No ready compatible {role.upper()} engine selected")
        if model and model != row["model"]:
            raise ValueError(f"{role.upper()} model no longer matches the selected engine")
        effective = language or row["default_language"]
        if effective and row["languages"] and effective not in row["languages"]:
            raise ValueError(f"Unsupported {role.upper()} language {effective!r}")
        return SpeechTarget(row["id"], row["model"], effective), row["voices"]

    stt, _ = target("stt", stt_engine, stt_model, stt_language)
    tts, voices = target("tts", tts_engine, tts_model, tts_language)
    if tts.engine is None:
        voices = settings.tts_voice_list
    if voice:
        selected_voice = next((item for item in voices if item.casefold() == voice.casefold()), None)
        if selected_voice is None:
            raise ValueError(f"Unsupported TTS voice {voice!r}")
    elif voices:
        selected_voice = select_default_voice(settings, voices)
        if selected_voice is None:
            raise ValueError("Configured TTS voice is not offered by the selected engine")
    else:
        selected_voice = settings.tts_voice.strip() if "tts_voice" in settings.model_fields_set else None
    if selected_voice and selected_voice.startswith("clone:"):
        raise ValueError("Agent clone references are not supported")
    return SessionSpeech(stt, tts, selected_voice or None)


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
    try:
        entries = await fetch_inventory(settings, client)
    except RuntimeError:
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
