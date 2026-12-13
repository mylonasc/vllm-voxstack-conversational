"""Admin bridge (S09): translate admin load payloads to factory selections.

Shared validation for plan previews and supervisor loads.
"""

from __future__ import annotations

from dataclasses import replace
from shlex import join
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from .controller import Selection
    from .spec import ModelSpec

_TTS_ENGINES = {"tts", "qwen", "qwen3-tts"}

_OVERRIDE_KEYS = (
    "max_model_len",
    "kv_cache_memory_bytes",
    "gpu_memory_utilization",
    "compilation_config",
    "extra_args",
)


class InvalidAdminModel(ValueError):
    """The requested model is unknown or has no supported recipe for the slot."""


def admin_slot(value: object) -> Literal["stt", "tts"]:
    """Resolve documented aliases; only an omitted or blank slot defaults to STT."""
    if value is None:
        return "stt"
    if isinstance(value, str):
        text = value.strip().lower().replace("_", "-")
        if text in _TTS_ENGINES:
            return "tts"
        if text in {"", "stt", "voxtral"}:
            return "stt"
    raise ValueError(f"unknown engine {value!r}: expected 'stt' (or 'voxtral') or 'tts' (or 'qwen3-tts')")


def is_tts_engine(value: object) -> bool:
    """Return whether *value* is a recognized TTS alias."""
    try:
        return admin_slot(value) == "tts"
    except ValueError:
        return False


def supervisor_supports(spec: ModelSpec, slot: str) -> bool:
    recipe = {"stt": ("vllm", "voxtral"), "tts": ("vllm-omni", "qwen3-tts")}.get(slot)
    return spec.role == slot and (spec.runtime, spec.family) == recipe


def admin_load_to_selection(payload: dict) -> Selection:
    """Translate an admin ``/load`` payload to a factory :class:`Selection`.

    ``payload`` may contain ``model`` (required), ``engine`` (optional;
    recognized slot alias), plus the
    optional supervisor overrides ``max_model_len`` /
    ``kv_cache_memory_bytes`` / ``gpu_memory_utilization`` /
    ``compilation_config`` / ``extra_args`` which are passed as
    ``stt_overrides`` or ``tts_overrides``. ``llm_model`` defaults to
    ``"gpt-4o"``.

    Raises:
        ValueError: when ``model`` is absent or blank or the engine is invalid.
    """
    from factory.controller import Selection

    if not isinstance(payload, dict):
        raise ValueError("model is required")
    model = payload.get("model")
    if not isinstance(model, str) or not model.strip():
        raise ValueError("model is required")
    model_id = model.strip()
    tts = admin_slot(payload.get("engine")) == "tts"
    overrides: dict = {}
    for key in _OVERRIDE_KEYS:
        if key in payload:
            overrides[key] = payload[key]
    ov = dict(overrides) if overrides else None
    if tts:
        return Selection(
            stt_id=None,
            tts_id=model_id,
            llm_model="gpt-4o",
            stt_overrides=None,
            tts_overrides=ov,
        )
    return Selection(
        stt_id=model_id,
        tts_id=None,
        llm_model="gpt-4o",
        stt_overrides=ov,
        tts_overrides=None,
    )


def supervisor_load_payload(payload: dict, selection: Selection) -> dict:
    """Validate a catalog-backed supervisor recipe without replacing its defaults."""
    from apps.supervisor.vllm_supervisor import LoadOptions, normalize_family

    from .catalog import get_model

    slot = "tts" if selection.tts_id is not None else "stt"
    model = selection.tts_id if slot == "tts" else selection.stt_id
    spec = get_model(model) if model is not None else None
    if spec is None:
        raise InvalidAdminModel(f"unknown {slot} model {model!r}; see the factory catalog")
    if spec.role != slot:
        raise InvalidAdminModel(f"model {model!r} has role {spec.role!r}; the {slot} slot requires {slot!r}")
    if spec.runtime == "custom-harness":
        raise ValueError(f"model {model!r} is a custom-harness engine; use the factory plan and Compose workflow")
    if not supervisor_supports(spec, slot):
        raise InvalidAdminModel(f"model {model!r} has no {slot} supervisor recipe")
    family = spec.family
    for key in ("model_family", "family"):
        if key in payload:
            value = payload[key]
            if not isinstance(value, str) or normalize_family(value, spec.id) != family:
                raise ValueError(f"model {model!r} requires model_family {family!r}")
    overrides = selection.tts_overrides if slot == "tts" else selection.stt_overrides
    args = {**(overrides or {}), "model": spec.id, "model_family": family}
    # Run the same validation as /load but only forward fields the user set;
    # absent overrides must continue to inherit the running supervisor's config.
    checked = LoadOptions.from_payload(args, args).as_dict()
    return {key: checked[key] for key in args}


def admin_load_to_actions(payload: dict) -> dict:
    """Validate *payload* and return a JSON-serializable plan preview.

    Returns ``{"errors": [...]}`` when the selection is invalid, else
    ``{"selection": {...}, "actions": [{"kind": ..., "detail": ...}]}``.
    Propagates :exc:`ValueError` for a missing/blank ``model`` (caller
    maps it to HTTP 400).
    """
    from .catalog import get_model
    from .controller import plan, validate

    sel = admin_load_to_selection(payload)
    errors = validate(sel)
    if errors:
        return {"errors": errors}
    model_id = sel.tts_id or sel.stt_id
    spec = get_model(model_id) if model_id is not None else None
    if spec is not None and spec.runtime in {"vllm", "vllm-omni"}:
        try:
            checked = supervisor_load_payload(payload, sel)
        except InvalidAdminModel as exc:
            return {"errors": [{"code": "unsupported_capability", "message": str(exc)}]}
        overrides = {key: checked[key] for key in _OVERRIDE_KEYS if key in checked} or None
        if sel.tts_id is not None:
            sel = replace(sel, tts_overrides=overrides)
        else:
            sel = replace(sel, stt_overrides=overrides)
    actions = plan(sel)
    preview = {
        "selection": {
            "stt_id": sel.stt_id,
            "tts_id": sel.tts_id,
            "llm_model": sel.llm_model,
            "stt_device": sel.stt_device,
            "tts_device": sel.tts_device,
            "stt_overrides": sel.stt_overrides,
            "tts_overrides": sel.tts_overrides,
        },
        "actions": [{"kind": a.kind, "detail": a.detail} for a in actions],
    }
    if spec is not None and spec.runtime == "custom-harness":
        launch = next(action.detail for action in actions if action.kind == "start_service")
        # Pass an explicit empty slot: omitting either flag would select its
        # CLI default resident and could silently introduce a GPU workload.
        device_flag = "--tts-device" if sel.tts_id else "--stt-device"
        preview["compose_commands"] = [
            "PYTHONPATH=. " + join(["python", "-m", "factory", "up",
                                    "--stt", sel.stt_id or "", "--tts", sel.tts_id or "",
                                    device_flag, launch["device"], "--out", "compose.factory.yaml"]),
            "docker compose -p voxstack-local -f deploy/compose.yaml -f compose.factory.yaml up -d --build api",
        ]
    return preview


__all__ = [
    "is_tts_engine",
    "admin_slot",
    "admin_load_to_selection",
    "admin_load_to_actions",
]
