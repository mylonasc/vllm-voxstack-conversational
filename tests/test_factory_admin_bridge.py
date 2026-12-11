"""S09: admin bridge (load payload -> selection/actions)."""

from __future__ import annotations

import pytest

from factory.admin_bridge import (
    admin_load_to_actions,
    admin_load_to_selection,
    is_tts_engine,
)

VOXTRAL_ID = "mistralai/Voxtral-Mini-4B-Realtime-2602"
QWEN06_ID = "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice"


def test_is_tts_engine_variants() -> None:
    assert is_tts_engine("tts")
    assert is_tts_engine("qwen")
    assert is_tts_engine("qwen3-tts")
    assert is_tts_engine("qwen3_tts")
    assert not is_tts_engine(None)
    assert not is_tts_engine("")
    assert not is_tts_engine("stt")


def test_stt_payload_routes_to_stt_slot() -> None:
    sel = admin_load_to_selection({"model": VOXTRAL_ID})
    assert sel.stt_id == VOXTRAL_ID
    assert sel.tts_id is None


def test_engine_tts_routes_to_tts_slot() -> None:
    for engine in ("tts", "qwen", "qwen3-tts", "qwen3_tts"):
        sel = admin_load_to_selection({"model": QWEN06_ID, "engine": engine})
        assert sel.tts_id == QWEN06_ID, engine
        assert sel.stt_id is None, engine


def test_overrides_routed_to_slot() -> None:
    sel = admin_load_to_selection(
        {"model": VOXTRAL_ID, "max_model_len": 2048, "extra_args": ["--x"]}
    )
    assert sel.stt_overrides == {"max_model_len": 2048, "extra_args": ["--x"]}
    assert sel.tts_overrides is None
    sel2 = admin_load_to_selection(
        {"model": QWEN06_ID, "engine": "tts", "max_model_len": 1024}
    )
    assert sel2.tts_overrides == {"max_model_len": 1024}
    assert sel2.stt_overrides is None


def test_missing_model_raises() -> None:
    with pytest.raises(ValueError, match="model is required"):
        admin_load_to_selection({})
    with pytest.raises(ValueError, match="model is required"):
        admin_load_to_selection({"model": "  "})
    with pytest.raises(ValueError, match="model is required"):
        admin_load_to_selection({"engine": "tts"})


def test_unknown_model_errors_unsupported_capability() -> None:
    result = admin_load_to_actions({"model": "no/such-model"})
    assert "errors" in result
    assert any(e["code"] == "unsupported_capability" for e in result["errors"])


def test_valid_voxtral_payload_supervisor_load() -> None:
    result = admin_load_to_actions({"model": VOXTRAL_ID})
    assert "errors" not in result
    assert result["selection"]["stt_id"] == VOXTRAL_ID
    kinds = [a["kind"] for a in result["actions"]]
    assert "supervisor_load" in kinds
    targets = [
        a["detail"]["target"]
        for a in result["actions"]
        if a["kind"] == "supervisor_load"
    ]
    assert "vllm:8001" in targets


def test_valid_tts_payload_targets_tts_supervisor() -> None:
    result = admin_load_to_actions({"model": QWEN06_ID, "engine": "tts"})
    assert "errors" not in result
    assert result["selection"]["tts_id"] == QWEN06_ID
    targets = [
        a["detail"]["target"]
        for a in result["actions"]
        if a["kind"] == "supervisor_load"
    ]
    assert "vllm-tts:8001" in targets
