"""S01: factory catalog lists selectable STT/TTS with ports matching registry."""

from __future__ import annotations

from engines.ports import ENGINE_FAMILIES, PORTS
from factory import get_model, list_models


def test_counts() -> None:
    stt = list_models("stt")
    tts = list_models("tts")
    assert len(stt) >= 7, f"expected >=7 STT, got {len(stt)}"
    assert len(tts) >= 4, f"expected >=4 TTS, got {len(tts)}"


def test_required_fields() -> None:
    for m in list_models():
        assert m.id and m.role in {"stt", "tts", "llm"}
        assert m.family
        assert m.params
        assert m.license, m.id
        # capabilities may be {} when no capability.json (offline/community),
        # but the attribute must exist for S02 merge.
        assert isinstance(m.capabilities, dict), m.id


def test_ports_match_registry() -> None:
    for m in list_models():
        if m.serving is None:
            continue
        fam = m.serving.family
        # vLLM resident families map to vllm-stt / vllm-tts port keys.
        if fam in {"voxtral", "qwen3-tts"}:
            key = "vllm-tts" if m.role == "tts" else "vllm-stt"
        else:
            key = fam
            assert fam in ENGINE_FAMILIES, f"{m.id}: family {fam} not routable"
        want = PORTS[key]
        assert m.serving.host_port == want["host"], f"{m.id}: host port"
        assert m.serving.container_port == want["container"], f"{m.id}: container port"


def test_known_ids_resolve() -> None:
    assert get_model("mistralai/Voxtral-Mini-4B-Realtime-2602") is not None
    assert get_model("Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice") is not None
    assert get_model("ibm-granite/granite-speech-5.0-470m-turboctc") is not None
    assert get_model("kyutai/pocket-tts") is not None
    assert get_model("no/such-model") is None
