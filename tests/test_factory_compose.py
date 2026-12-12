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


def test_port_remap_flows_into_ports_not_container(
    monkeypatch, tmp_path=None
) -> None:
    """VOXSTACK_PORT_<FAMILY> remaps the host side only (QW6)."""
    import os

    from factory import ports as _ports

    monkeypatch.setenv("VOXSTACK_PORT_FASTER_WHISPER", "8029")
    sel = Selection(stt_id=FASTER_WHISPER_ID, tts_id=None)
    override = build_override(sel)
    svc = override["services"]["faster-whisper"]
    assert svc["ports"] == ["8029:8019"], (
        "host remap must change published port, never the container port"
    )
    # Effective URL follows the remap.
    assert _ports.engine_url("faster-whisper") == "http://127.0.0.1:8029"
    # Invalid overrides fail fast instead of binding the wrong port.
    monkeypatch.setenv("VOXSTACK_PORT_FASTER_WHISPER", "notaport")
    try:
        _ports.host_port("faster-whisper")
    except ValueError:
        pass
    else:
        raise AssertionError("non-numeric VOXSTACK_PORT_* must raise ValueError")
    # Cleanup check: unset falls back to canonical.
    monkeypatch.delenv("VOXSTACK_PORT_FASTER_WHISPER")
    assert os.environ.get("VOXSTACK_PORT_FASTER_WHISPER") is None


def test_host_bind_cache_has_no_top_level_volumes(monkeypatch) -> None:
    """Host-path VOXSTACK_HF_CACHE must not emit a top-level volumes key."""
    monkeypatch.setenv("VOXSTACK_HF_CACHE", "/mnt/big/hf-cache")
    sel = Selection(stt_id=FASTER_WHISPER_ID, tts_id=None)
    override = build_override(sel)
    svc = override["services"]["faster-whisper"]
    assert svc["volumes"] == ["/mnt/big/hf-cache:/cache/huggingface"]
    assert "volumes" not in override, (
        "host bind must not create a top-level volumes section"
    )
    assert svc["environment"]["HF_HOME"] == "/cache/huggingface"
    assert svc["environment"]["HF_HUB_CACHE"] == "/cache/huggingface/hub"


def test_named_volume_cache_emits_top_level_volumes(monkeypatch) -> None:
    monkeypatch.setenv("VOXSTACK_HF_CACHE", "my-vol")
    sel = Selection(stt_id=FASTER_WHISPER_ID, tts_id=None)
    override = build_override(sel)
    assert override["volumes"] == {"my-vol": {}}
    assert override["services"]["faster-whisper"]["volumes"] == [
        "my-vol:/cache/huggingface"
    ]


def test_compose_config_accepts_generated_override(tmp_path) -> None:
    """QW4: the generator's product must be consumable by docker compose.

    Runs `docker compose -f deploy/compose.yaml -f <gen> config` (no images,
    no GPU, just the CLI). Skipped when docker is unavailable.
    """
    import shutil
    import subprocess
    from pathlib import Path as _Path

    if shutil.which("docker") is None:
        import pytest

        pytest.skip("docker CLI not available")
    sel = Selection(stt_id=FASTER_WHISPER_ID, tts_id=QWEN06_ID)
    target = tmp_path / "compose.factory.yaml"
    write_override(target, sel)
    base = str(_Path(__file__).resolve().parent.parent / "deploy" / "compose.yaml")
    proc = subprocess.run(
        ["docker", "compose", "-f", base, "-f", str(target), "config"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, f"docker compose config failed:\n{proc.stderr[:2000]}"
    assert "faster-whisper" in proc.stdout
    assert "vllm-tts" in proc.stdout
