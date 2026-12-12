"""S09: compose override generation + YAML emitter + atomic write."""

from __future__ import annotations

from factory.catalog import get_model
from factory.compose import (
    build_override,
    dump_compose_yaml,
    model_family_for_supervisor,
    write_override,
)
from factory.controller import Selection

VOXTRAL_ID = "mistralai/Voxtral-Mini-4B-Realtime-2602"
QWEN06_ID = "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice"
FASTER_WHISPER_ID = "Systran/faster-whisper-base"
NEMOTRON_ID = "nvidia/nemotron-speech-streaming-en-0.6b"


def test_model_family_for_supervisor() -> None:
    assert model_family_for_supervisor(get_model(VOXTRAL_ID)) == "voxtral"
    assert model_family_for_supervisor(get_model(QWEN06_ID)) == "qwen3-tts"
    assert model_family_for_supervisor(get_model(FASTER_WHISPER_ID)) == "auto"


def test_vllm_pair_override_contains_model_family() -> None:
    sel = Selection(stt_id=VOXTRAL_ID, tts_id=QWEN06_ID)
    override = build_override(sel)
    assert set(override) == {"services"}
    vllm = override["services"]["vllm"]
    assert vllm["environment"]["MODEL"] == VOXTRAL_ID
    assert vllm["environment"]["MODEL_FAMILY"] == "voxtral"
    tts = override["services"]["vllm-tts"]
    assert tts["environment"]["MODEL"] == QWEN06_ID
    assert tts["environment"]["MODEL_FAMILY"] == "qwen3-tts"


def test_custom_harness_cpu_has_no_deploy() -> None:
    sel = Selection(stt_id=FASTER_WHISPER_ID, tts_id=None)
    override = build_override(sel)
    svc = override["services"]["faster-whisper"]
    assert svc["image"]
    assert svc["ports"] == ["8019:8019"]
    assert svc["volumes"] == ["voxstack-hf-cache:/cache/huggingface"]
    assert isinstance(svc["environment"], dict)
    assert svc["environment"]["HF_HOME"] == "/cache/huggingface"
    assert "deploy" not in svc


def test_exclusive_cuda_has_deploy_reservation() -> None:
    sel = Selection(stt_id=NEMOTRON_ID, stt_device="cuda", tts_id=None)
    override = build_override(sel)
    svc = override["services"]["nemotron-streaming"]
    assert "deploy" in svc
    devices = svc["deploy"]["resources"]["reservations"]["devices"]
    assert devices
    assert devices[0]["driver"] == "nvidia"
    assert "gpu" in devices[0]["capabilities"]


def test_empty_selection_empty_services() -> None:
    assert build_override(Selection(stt_id=None, tts_id=None)) == {"services": {}}


def test_dump_contains_expected_keys() -> None:
    sel = Selection(stt_id=VOXTRAL_ID, tts_id=QWEN06_ID)
    text = dump_compose_yaml(build_override(sel))
    assert "services:" in text
    assert "vllm:" in text
    assert "MODEL:" in text


def test_dump_quotes_colon_hash_and_leading_spaces() -> None:
    text = dump_compose_yaml({"services": {"demo": {"environment": {"X": "a:b"}}}})
    assert '"a:b"' in text
    text2 = dump_compose_yaml({"services": {"demo": {"environment": {"X": "a#b"}}}})
    assert '"a#b"' in text2
    text3 = dump_compose_yaml({"services": {"demo": {"environment": {"X": " leading"}}}})
    assert '" leading"' in text3


def test_write_override_round_trip(tmp_path) -> None:
    sel = Selection(stt_id=VOXTRAL_ID, tts_id=QWEN06_ID)
    target = tmp_path / "compose.factory.yaml"
    out = write_override(target, sel)
    assert out == str(target)
    text = target.read_text(encoding="utf-8")
    assert "MODEL:" in text
    assert VOXTRAL_ID in text
    assert QWEN06_ID in text
    assert "services:" in text
