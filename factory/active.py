"""Merged live selection (S08): stdlib-only, never raises.

``active()`` folds sources of truth in increasing precedence into one
Selection-like dict ``{"stt_id", "tts_id", "llm_model"}``:

1. built-in defaults (the resident vLLM pair),
2. desired-state file (``factory.services.state``),
3. harness ``/v1/models`` entries (custom-harness families),
4. live supervisor ``/status`` payloads (truth for the resident pair),
5. agent settings (operator config wins).

Only catalog-known ids with a matching role are accepted per slot. Missing
files, down engines, and garbage input types are ignored, so this function
never raises -- it degrades to defaults, mirroring ``apps/agent/capabilities.py``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .catalog import get_model
from .services.state import load_state

DEFAULT_STT_ID = "mistralai/Voxtral-Mini-4B-Realtime-2602"
DEFAULT_TTS_ID = "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice"
DEFAULT_LLM_MODEL = "gpt-4o"

_STT_STATUS_KEYS = ("stt", "vllm:8001", "vllm")
_TTS_STATUS_KEYS = ("tts", "vllm-tts:8001", "vllm-tts")
_STT_SETTING_KEYS = ("stt_id", "stt_model", "stt")
_TTS_SETTING_KEYS = ("tts_id", "tts_model", "tts")
_LLM_SETTING_KEYS = ("llm_model", "llm", "model", "openai_model", "OPENAI_MODEL")


def _known(role: str, value: Any) -> str | None:
    """Return *value* when it is a catalog id with *role*, else None."""
    try:
        if not isinstance(value, str) or not value.strip():
            return None
        spec = get_model(value)
        if spec is None or getattr(spec, "role", None) != role:
            return None
        return spec.id
    except Exception:
        return None


def _status_model(entry: Any) -> str | None:
    """Extract one model id from a supervisor status payload or plain string."""
    try:
        if isinstance(entry, str):
            return entry if entry.strip() else None
        if isinstance(entry, dict):
            for key in ("model", "model_id", "current_model", "id"):
                val = entry.get(key)
                if isinstance(val, str) and val.strip():
                    return val
        return None
    except Exception:
        return None


def _supervisor_candidates(status: Any) -> tuple[list[str], list[str]]:
    """Split a supervisor status payload into (stt_models, tts_models)."""
    stt: list[str] = []
    tts: list[str] = []
    try:
        if isinstance(status, dict):
            for key in _STT_STATUS_KEYS:
                if key in status:
                    model = _status_model(status[key])
                    if model:
                        stt.append(model)
            for key in _TTS_STATUS_KEYS:
                if key in status:
                    model = _status_model(status[key])
                    if model:
                        tts.append(model)
            if not stt and not tts:
                # Bare single-supervisor status (or {"data": [...]});
                # role-checked on assignment, so append to both lists.
                model = _status_model(status)
                if model:
                    stt.append(model)
                    tts.append(model)
                data = status.get("data")
                if isinstance(data, (list, tuple)):
                    for item in data:
                        model = _status_model(item)
                        if model:
                            stt.append(model)
                            tts.append(model)
        elif isinstance(status, (list, tuple)):
            for item in status:
                model = _status_model(item)
                if model:
                    stt.append(model)
                    tts.append(model)
    except Exception:
        return [], []
    return stt, tts


def _harness_ids(value: Any) -> list[str]:
    """Unwrap harness ``/v1/models`` entries into plain id strings."""
    out: list[str] = []
    try:
        entries: Any = value
        if isinstance(value, dict) and isinstance(value.get("data"), (list, tuple)):
            entries = value["data"]
        elif isinstance(value, (dict, str)):
            entries = [value]
        elif not isinstance(value, (list, tuple)):
            return []
        for entry in entries:
            if isinstance(entry, str):
                if entry.strip():
                    out.append(entry)
            elif isinstance(entry, dict):
                for key in ("id", "model", "model_id", "name"):
                    val = entry.get(key)
                    if isinstance(val, str) and val.strip():
                        out.append(val)
                        break
    except Exception:
        return []
    return out


def _setting_value(raw: Any) -> Any:
    """Unwrap ``{"model": ...}``-shaped settings, else pass through."""
    try:
        if isinstance(raw, dict):
            for key in ("model", "id", "model_id"):
                val = raw.get(key)
                if isinstance(val, str) and val.strip():
                    return val
            return None
        return raw
    except Exception:
        return None


def active(
    desired_path: str | Path | None = None,
    supervisor_status: Any = None,
    harness_models: Any = None,
    agent_settings: Any = None,
) -> dict[str, str]:
    """Return the merged live selection ``{stt_id, tts_id, llm_model}``.

    Every source is optional and best-effort; failures degrade to the
    built-in defaults. Never raises.
    """
    try:
        stt_id = DEFAULT_STT_ID
        tts_id = DEFAULT_TTS_ID
        llm_model = DEFAULT_LLM_MODEL

        if desired_path:
            state = load_state(desired_path)
            hit = _known("stt", getattr(state, "stt_id", None))
            if hit is not None:
                stt_id = hit
            hit = _known("tts", getattr(state, "tts_id", None))
            if hit is not None:
                tts_id = hit
            llm = getattr(state, "llm_model", None)
            if isinstance(llm, str) and llm.strip():
                llm_model = llm.strip()

        for raw in _harness_ids(harness_models):
            hit = _known("stt", raw)
            if hit is not None:
                stt_id = hit
                continue
            hit = _known("tts", raw)
            if hit is not None:
                tts_id = hit

        stt_cands, tts_cands = _supervisor_candidates(supervisor_status)
        for cand in stt_cands:
            hit = _known("stt", cand)
            if hit is not None:
                stt_id = hit
        for cand in tts_cands:
            hit = _known("tts", cand)
            if hit is not None:
                tts_id = hit

        if isinstance(agent_settings, dict):
            for key in _STT_SETTING_KEYS:
                hit = _known("stt", _setting_value(agent_settings.get(key)))
                if hit is not None:
                    stt_id = hit
                    break
            for key in _TTS_SETTING_KEYS:
                hit = _known("tts", _setting_value(agent_settings.get(key)))
                if hit is not None:
                    tts_id = hit
                    break
            for key in _LLM_SETTING_KEYS:
                val = _setting_value(agent_settings.get(key))
                if isinstance(val, str) and val.strip():
                    llm_model = val.strip()
                    break

        return {"stt_id": stt_id, "tts_id": tts_id, "llm_model": llm_model}
    except Exception:
        return {
            "stt_id": DEFAULT_STT_ID,
            "tts_id": DEFAULT_TTS_ID,
            "llm_model": DEFAULT_LLM_MODEL,
        }


__all__ = [
    "DEFAULT_LLM_MODEL",
    "DEFAULT_STT_ID",
    "DEFAULT_TTS_ID",
    "active",
]
