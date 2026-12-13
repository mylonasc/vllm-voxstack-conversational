"""Admin bridge (S09): translate admin load payloads to factory selections.

Stdlib-only. Mirrors ``apps/admin/main.py::_is_tts_engine`` so the dry-run
``POST /api/models/plan`` path and the offline CLI agree on slot routing.
"""

from __future__ import annotations

_TTS_ENGINES = {"tts", "qwen", "qwen3-tts"}

_OVERRIDE_KEYS = (
    "max_model_len",
    "kv_cache_memory_bytes",
    "gpu_memory_utilization",
    "compilation_config",
    "extra_args",
)


def is_tts_engine(value) -> bool:
    """Return True when *value* names the TTS engine.

    Accepts ``tts``, ``qwen``, ``qwen3-tts`` and the ``qwen3_tts``
    underscore spelling (mirrors ``admin.main._is_tts_engine``).
    """
    try:
        text = str(value or "").strip().lower().replace("_", "-")
    except Exception:
        return False
    return text in _TTS_ENGINES or text == "qwen3-tts"


def admin_load_to_selection(payload: dict):
    """Translate an admin ``/load`` payload to a factory :class:`Selection`.

    ``payload`` may contain ``model`` (required), ``engine`` (optional;
    TTS-ish values route to the TTS slot, anything else to STT), plus the
    optional supervisor overrides ``max_model_len`` /
    ``kv_cache_memory_bytes`` / ``gpu_memory_utilization`` /
    ``compilation_config`` / ``extra_args`` which are passed as
    ``stt_overrides`` or ``tts_overrides``. ``llm_model`` defaults to
    ``"gpt-4o"``.

    Raises:
        ValueError: when ``model`` is absent or blank.
    """
    from factory.controller import Selection

    if not isinstance(payload, dict):
        raise ValueError("model is required")
    model = payload.get("model")
    if not isinstance(model, str) or not model.strip():
        raise ValueError("model is required")
    model_id = model.strip()
    tts = is_tts_engine(payload.get("engine"))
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
            stt_device="cpu",
            tts_device="cpu",
            stt_overrides=None,
            tts_overrides=ov,
        )
    return Selection(
        stt_id=model_id,
        tts_id=None,
        llm_model="gpt-4o",
        stt_device="cpu",
        tts_device="cpu",
        stt_overrides=ov,
        tts_overrides=None,
    )


def admin_load_to_actions(payload: dict) -> dict:
    """Validate *payload* and return a JSON-serializable plan preview.

    Returns ``{"errors": [...]}`` when the selection is invalid, else
    ``{"selection": {...}, "actions": [{"kind": ..., "detail": ...}]}``.
    Propagates :exc:`ValueError` for a missing/blank ``model`` (caller
    maps it to HTTP 400).
    """
    from factory.controller import plan, validate

    sel = admin_load_to_selection(payload)
    errors = validate(sel)
    if errors:
        return {"errors": errors}
    actions = plan(sel)
    return {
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


__all__ = [
    "is_tts_engine",
    "admin_load_to_selection",
    "admin_load_to_actions",
]
