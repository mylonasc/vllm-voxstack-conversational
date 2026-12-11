"""Factory capability compat (S02): stdlib-only, no gateway imports.

Merges live adapter capability records with static ``capability.json``
file records into one v0.2-shaped dict, plus voice/language validators
mirroring ``engines/harness/harness.py``.
"""

from __future__ import annotations

from typing import Any

CAPABILITY_KEYS = (
    "id",
    "version",
    "tasks",
    "input_streaming",
    "output_streaming",
    "partials",
    "turn_ownership",
    "overlap",
    "timestamps",
    "languages",
    "voices",
    "voice_cloning",
    "voice_ref_kinds",
    "concurrency",
    "queue_depth",
    "session_affinity",
    "transports",
    "license",
    "extras",
    "provenance",
)

_AUDIO_SUFFIXES = (".wav", ".mp3", ".flac", ".ogg", ".m4a")
_PATH_PREFIXES = ("hf://", "/", "./", "../")


def _as_dict(value: Any) -> dict:
    return value if isinstance(value, dict) else {}


def _as_list(value: Any) -> list:
    if isinstance(value, (list, tuple)):
        return list(value)
    return []


def _non_empty_list(value: Any) -> list | None:
    if isinstance(value, (list, tuple)) and len(value) > 0:
        return list(value)
    return None


def _non_empty_str(value: Any) -> str | None:
    if isinstance(value, str) and value.strip():
        return value
    return None


def _pick_str(adapter: Any, file: Any, default: str) -> str:
    hit = _non_empty_str(adapter)
    if hit is not None:
        return hit
    hit = _non_empty_str(file)
    if hit is not None:
        return hit
    return default


def _pick_list(adapter: Any, file: Any, default: list) -> list:
    hit = _non_empty_list(adapter)
    if hit is not None:
        return hit
    hit = _non_empty_list(file)
    if hit is not None:
        return hit
    return list(default)


def _pick_bool(adapter: Any, file: Any, default: bool) -> bool:
    if isinstance(adapter, bool):
        return adapter
    if isinstance(file, bool):
        return file
    return default


def _pick_int(adapter: Any, file: Any, default: int) -> int:
    # bool is a subclass of int; exclude it explicitly.
    if isinstance(adapter, int) and not isinstance(adapter, bool):
        return adapter
    if isinstance(file, int) and not isinstance(file, bool):
        return file
    return default


def _union_tasks(adapter: Any, file: Any) -> list:
    out: list = []
    seen: set = set()
    for value in (_as_list(adapter) + _as_list(file)):
        if value in seen:
            continue
        seen.add(value)
        out.append(value)
    return out


def merge_capabilities(
    adapter: dict | None, file_caps: dict | None, model_id: str
) -> dict:
    """Merge adapter + file capability records into a v0.2 dict.

    Precedence: ``file_caps`` wins for voices/languages/extras/license/
    concurrency when non-empty, else adapter. ``tasks`` is the union
    preserving order (adapter first). ``id`` is adapter.id or file.id or
    ``model_id``. ``version`` defaults to ``"0.2"``. Never raises on
    empty/None inputs.
    """
    try:
        a = _as_dict(adapter)
        f = _as_dict(file_caps)
        mid = model_id if isinstance(model_id, str) else str(model_id or "")

        cap_id = _non_empty_str(a.get("id")) or _non_empty_str(f.get("id")) or mid

        # File wins when non-empty for these five keys, else adapter.
        voices = _non_empty_list(f.get("voices"))
        if voices is None:
            voices = _non_empty_list(a.get("voices")) or []
        languages = _non_empty_list(f.get("languages"))
        if languages is None:
            languages = _non_empty_list(a.get("languages")) or []
        extras = _non_empty_list(f.get("extras"))
        if extras is None:
            extras = _non_empty_list(a.get("extras")) or []
        lic = _non_empty_str(f.get("license"))
        if lic is None:
            lic = _non_empty_str(a.get("license")) or ""
        concurrency = _non_empty_str(f.get("concurrency"))
        if concurrency is None:
            concurrency = _non_empty_str(a.get("concurrency")) or "shared-server"

        provenance: dict = {}
        for side in (f, a):  # adapter wins on key conflicts
            raw = side.get("provenance")
            if isinstance(raw, dict):
                provenance.update(raw)

        return {
            "id": cap_id,
            "version": _pick_str(a.get("version"), f.get("version"), "0.2"),
            "tasks": _union_tasks(a.get("tasks"), f.get("tasks")),
            "input_streaming": _pick_str(
                a.get("input_streaming"), f.get("input_streaming"), "complete"
            ),
            "output_streaming": _pick_str(
                a.get("output_streaming"), f.get("output_streaming"), "buffered"
            ),
            "partials": _pick_str(a.get("partials"), f.get("partials"), "none"),
            "turn_ownership": _pick_str(
                a.get("turn_ownership"), f.get("turn_ownership"), "external"
            ),
            "overlap": _pick_bool(a.get("overlap"), f.get("overlap"), False),
            "timestamps": _pick_str(
                a.get("timestamps"), f.get("timestamps"), "none"
            ),
            "languages": languages,
            "voices": voices,
            "voice_cloning": _pick_bool(
                a.get("voice_cloning"), f.get("voice_cloning"), False
            ),
            "voice_ref_kinds": _pick_list(
                a.get("voice_ref_kinds"), f.get("voice_ref_kinds"), ["name"]
            ),
            "concurrency": concurrency,
            "queue_depth": _pick_int(a.get("queue_depth"), f.get("queue_depth"), 0),
            "session_affinity": _pick_bool(
                a.get("session_affinity"), f.get("session_affinity"), False
            ),
            "transports": _pick_list(
                a.get("transports"), f.get("transports"), ["http"]
            ),
            "license": lic,
            "extras": extras,
            "provenance": provenance,
        }
    except Exception:
        # Never raise: return a minimal valid record.
        mid = model_id if isinstance(model_id, str) else ""
        return {
            "id": mid,
            "version": "0.2",
            "tasks": [],
            "input_streaming": "complete",
            "output_streaming": "buffered",
            "partials": "none",
            "turn_ownership": "external",
            "overlap": False,
            "timestamps": "none",
            "languages": [],
            "voices": [],
            "voice_cloning": False,
            "voice_ref_kinds": ["name"],
            "concurrency": "shared-server",
            "queue_depth": 0,
            "session_affinity": False,
            "transports": ["http"],
            "license": "",
            "extras": [],
            "provenance": {},
        }


def validate_voice(caps: dict, voice: str | None) -> str | None:
    """Return None when voice is acceptable, else ``"invalid_voice"``.

    Mirrors ``engines/harness/harness.py`` ``_check_voice``: empty voice
    or empty catalog is ok; catalog match is case-insensitive; ``clone:``
    refs need ``voice_cloning`` plus ``"clone"`` in ``voice_ref_kinds``;
    ``hf://`` / path-like / audio-extension refs need ``"audio"`` kind.
    """
    if not voice:
        return None
    if not isinstance(caps, dict):
        return None
    catalog = caps.get("voices") or []
    if not isinstance(catalog, (list, tuple)):
        return None
    if len(catalog) == 0:
        return None
    try:
        known = {str(v).lower() for v in catalog}
    except Exception:
        return None
    v = voice if isinstance(voice, str) else str(voice)
    if v.lower() in known:
        return None
    kinds = caps.get("voice_ref_kinds") or ["name"]
    if not isinstance(kinds, (list, tuple)):
        kinds = ["name"]
    if v.startswith("clone:") and "clone" in kinds:
        if caps.get("voice_cloning"):
            return None
        return "invalid_voice"
    if "audio" in kinds and (
        v.startswith(_PATH_PREFIXES) or v.lower().endswith(_AUDIO_SUFFIXES)
    ):
        return None
    return "invalid_voice"


def validate_language(caps: dict, language: str | None) -> str | None:
    """Return None when language is acceptable, else ``"unsupported_language"``."""
    if not language:
        return None
    if not isinstance(caps, dict):
        return None
    declared = caps.get("languages") or []
    if not isinstance(declared, (list, tuple)):
        return None
    if len(declared) == 0:
        return None
    try:
        if language in declared:
            return None
    except Exception:
        return None
    return "unsupported_language"


def effective_capabilities(model: Any) -> dict:
    """Return the merged v0.2 capability dict for a ModelSpec or dict.

    ``ModelSpec.capabilities`` already holds the file record, so merge it
    as the adapter side against an empty file side and fill ``id`` from
    the model id / capability id.
    """
    try:
        if model is None:
            return merge_capabilities({}, {}, "")
        if isinstance(model, dict):
            if "capabilities" in model:
                raw = model.get("capabilities")
                adapter = raw if isinstance(raw, dict) else {}
                mid = model.get("id") or model.get("capability_id") or ""
            else:
                # Plain capabilities dict passed directly.
                adapter = model
                mid = model.get("id") or ""
        else:
            raw = getattr(model, "capabilities", {}) or {}
            adapter = raw if isinstance(raw, dict) else {}
            mid = getattr(model, "id", "") or getattr(model, "capability_id", "") or ""
        if not isinstance(mid, str):
            mid = str(mid)
        return merge_capabilities(adapter, {}, mid)
    except Exception:
        return merge_capabilities({}, {}, "")
