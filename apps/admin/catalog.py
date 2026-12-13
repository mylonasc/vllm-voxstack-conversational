"""Project the factory's installable models into dashboard rows."""

from factory.admin_bridge import supervisor_supports
from factory.catalog import list_models


def catalog() -> list[dict[str, object]]:
    entries = []
    for model in list_models():
        if model.role not in {"stt", "tts"}:
            continue
        custom = model.runtime == "custom-harness"
        entries.append({
            "id": model.id,
            "role": model.role,
            "family": model.family,
            "runtime": model.runtime,
            "parameters": model.params,
            "notes": model.notes,
            "streaming": model.streaming,
            "tts": model.role == "tts",
            "task": "text-to-speech" if model.role == "tts" else "realtime STT" if model.streaming else "batch STT",
            "gateway_compatible": model.gateway_compatible,
            "supervisor_loadable": supervisor_supports(model, model.role),
            "factory_host_port": model.serving.host_port if custom and model.serving else None,
        })
    return entries
