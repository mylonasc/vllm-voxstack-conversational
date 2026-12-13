"""Binding selection and observed inventory for the gateway speech routes."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any, Literal

import httpx

from .adapters.registry import infer_stt_backend, infer_tts_backend
from .config import CUSTOM_ENGINE_ROLES, EngineBinding, Settings

Role = Literal["stt", "tts"]


@dataclass(frozen=True)
class ObservedEngine:
    binding: EngineBinding
    status: str
    model: str | None = None
    capabilities: dict[str, Any] | None = None
    status_detail: str | None = None

    def public(self, *, default: bool) -> dict[str, object]:
        return {
            "id": self.binding.id, "object": "engine", "role": self.binding.role,
            "runtime": self.binding.runtime, "default": default, "status": self.status,
            "model": self.model, "configured_model": self.binding.model,
            "default_language": self.binding.default_language,
            "capabilities": self.capabilities or {},
            "status_detail": self.status_detail,
        }


def bindings(settings: Settings) -> list[EngineBinding]:
    if settings.engine_bindings is not None:
        return settings.engine_bindings
    residents = [
        EngineBinding(id="voxtral", role="stt", base_url=settings.vllm_base_url, runtime="vllm"),
        EngineBinding(id="qwen3-tts", role="tts", base_url=settings.tts_base_url(), runtime="vllm-omni"),
    ]
    return residents + [
        EngineBinding(id=family, role=CUSTOM_ENGINE_ROLES[family], base_url=url,
                      runtime="custom-harness", default_language="en" if family == "libra-tts" else None)
        for family, url in settings.engine_base_urls.items() if family in CUSTOM_ENGINE_ROLES and url
    ]


def select_binding(settings: Settings, role: Role, engine: str | None) -> EngineBinding:
    for binding in bindings(settings):
        if binding.role == role and (engine is None or binding.id == engine):
            return binding
    raise ValueError(f"No configured {role.upper()} engine" if engine is None else
                     f"Unknown {role.upper()} engine {engine!r}")


def upstream_headers(settings: Settings, binding: EngineBinding) -> dict[str, str]:
    if binding.runtime != "custom-harness" and settings.vllm_api_key:
        return {"Authorization": f"Bearer {settings.vllm_api_key}"}
    return {}


async def observe(settings: Settings, client: httpx.AsyncClient, binding: EngineBinding) -> ObservedEngine:
    url = str(binding.base_url).rstrip("/")
    headers = upstream_headers(settings, binding)
    timeout = min(settings.upstream_connect_timeout, 3.0)
    ready_path = "/ready" if binding.runtime == "custom-harness" else "/health"
    if binding.id == "cohere-transcribe":
        ready_path = "/v1/models"
    try:
        readiness = await client.get(url + ready_path, headers=headers, timeout=timeout)
        if readiness.status_code != 200:
            return ObservedEngine(
                binding, "loading" if readiness.status_code == 503 else "unavailable",
                status_detail=f"Readiness probe returned HTTP {readiness.status_code}.",
            )
        response = (readiness if ready_path == "/v1/models" else
                    await client.get(url + "/v1/models", headers=headers, timeout=timeout))
        if response.status_code != 200:
            return ObservedEngine(binding, "unavailable",
                                  status_detail=f"Model listing returned HTTP {response.status_code}.")
        payload = response.json()
    except httpx.TimeoutException:
        return ObservedEngine(binding, "unavailable", status_detail="Engine probe timed out.")
    except httpx.HTTPError:
        return ObservedEngine(binding, "unavailable", status_detail="Gateway could not reach the engine.")
    except ValueError:
        return ObservedEngine(binding, "unavailable", status_detail="Engine returned an invalid model listing.")
    entries = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(entries, list):
        return ObservedEngine(binding, "unavailable", status_detail="Engine returned an invalid model listing.")
    observed: list[tuple[str, dict[str, Any]]] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        caps = entry.get("capabilities")
        caps = caps if isinstance(caps, dict) else {}
        provenance = caps.get("provenance")
        reported = provenance.get("model") if isinstance(provenance, dict) else None
        model = reported or entry.get("id")
        if isinstance(model, str) and model:
            observed.append((model, caps))
    if not observed:
        return ObservedEngine(binding, "unavailable", status_detail="Engine did not report a model.")
    if binding.model is None:
        model, caps = observed[0]
    else:
        match = next((item for item in observed if item[0] == binding.model), None)
        if match is None:
            return ObservedEngine(binding, "model_mismatch", observed[0][0],
                                  status_detail="The configured model is missing from the engine's model listing.")
        model, caps = match
    if not caps:
        infer = infer_stt_backend if binding.role == "stt" else infer_tts_backend
        caps = infer(model, base_url=url).capabilities().to_dict()
    return ObservedEngine(binding, "ready", model, caps)


async def inventory(settings: Settings, client: httpx.AsyncClient) -> list[ObservedEngine]:
    return list(await asyncio.gather(*(observe(settings, client, entry) for entry in bindings(settings))))
