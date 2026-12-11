"""Desired-state persistence (S04): stdlib-only, never raises on load."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class DesiredState:
    stt_id: str | None = None
    tts_id: str | None = None
    llm_model: str | None = None
    devices: dict[str, str] = field(default_factory=dict)


def save_state(path: str | Path, state: DesiredState) -> None:
    """Persist state atomically (tmp file + replace) as indented JSON."""
    target = Path(path)
    payload = {
        "stt_id": state.stt_id,
        "tts_id": state.tts_id,
        "llm_model": state.llm_model,
        "devices": dict(state.devices or {}),
    }
    parent = target.parent
    if str(parent) not in ("", "."):
        parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(target) + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(target)


def load_state(path: str | Path) -> DesiredState:
    """Load state; missing or corrupt files yield an empty DesiredState."""
    try:
        raw = Path(path).read_text(encoding="utf-8")
        data = json.loads(raw)
    except Exception:
        return DesiredState()
    if not isinstance(data, dict):
        return DesiredState()
    stt_id = data.get("stt_id")
    tts_id = data.get("tts_id")
    llm_model = data.get("llm_model")
    devices = data.get("devices")
    if stt_id is not None and not isinstance(stt_id, str):
        stt_id = None
    if tts_id is not None and not isinstance(tts_id, str):
        tts_id = None
    if llm_model is not None and not isinstance(llm_model, str):
        llm_model = None
    if not isinstance(devices, dict):
        devices = {}
    else:
        devices = {str(k): str(v) for k, v in devices.items()}
    return DesiredState(
        stt_id=stt_id, tts_id=tts_id, llm_model=llm_model, devices=devices
    )


__all__ = ["DesiredState", "save_state", "load_state"]
