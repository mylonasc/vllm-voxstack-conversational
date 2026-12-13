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
VOXTRAL_TTS_ID = "mistralai/Voxtral-4B-TTS-2603"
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


def test_norm_device_coercions() -> None:
    from factory.compose import _norm_device

    assert _norm_device(None) == "cpu"
    assert _norm_device("") == "cpu"
    assert _norm_device(123) == "cpu"
    assert _norm_device("  CUDA  ") == "cuda"
    assert _norm_device("cpu") == "cpu"


def test_model_family_serving_fallback_and_bad_spec() -> None:
    from types import SimpleNamespace

    # Empty family falls back to the serving record (normalized).
    assert (
        model_family_for_supervisor(
            SimpleNamespace(family="", serving=SimpleNamespace(family="voxtral"))
        )
        == "voxtral"
    )
    assert (
        model_family_for_supervisor(
            SimpleNamespace(family="", serving=SimpleNamespace(family="QWEN3-TTS"))
        )
        == "qwen3-tts"
    )
    assert (
        model_family_for_supervisor(SimpleNamespace(family="", serving=None))
        == "auto"
    )
    assert model_family_for_supervisor(SimpleNamespace(family="  Voxtral ")) == (
        "voxtral"
    )

    class _Bad:
        def __getattribute__(self, name):
            raise RuntimeError("boom")

    assert model_family_for_supervisor(_Bad()) == "auto"


def test_unknown_ids_are_skipped() -> None:
    sel = Selection(stt_id="no/such-model", tts_id="no/such-model")
    assert build_override(sel) == {"services": {}}


def test_catalog_failure_is_skipped(monkeypatch) -> None:
    import factory.catalog as _cat

    def boom(_id):
        raise RuntimeError("catalog down")

    monkeypatch.setattr(_cat, "get_model", boom)
    assert build_override(Selection(stt_id="x", tts_id="y"))["services"] == {}


def test_tts_vllm_runtime_uses_supervisor_family() -> None:
    sel = Selection(stt_id=None, tts_id=VOXTRAL_TTS_ID)
    override = build_override(sel)
    assert (
        override["services"]["vllm-tts"]["environment"]["MODEL_FAMILY"] == "voxtral"
    )


def test_duplicate_custom_family_second_slot_skipped() -> None:
    sel = Selection(stt_id=FASTER_WHISPER_ID, tts_id=FASTER_WHISPER_ID)
    override = build_override(sel)
    assert list(override["services"]) == ["faster-whisper", "api"]


def test_empty_family_skipped(monkeypatch) -> None:
    from types import SimpleNamespace

    import factory.catalog as _cat

    ghost = SimpleNamespace(
        id="ghost/x", runtime="custom-harness", family="", serving=None
    )
    monkeypatch.setattr(_cat, "get_model", lambda _id: ghost)
    assert build_override(Selection(stt_id="ghost/x"))["services"] == {}


def test_serving_none_skipped(monkeypatch) -> None:
    from types import SimpleNamespace

    import factory.catalog as _cat

    ghost = SimpleNamespace(
        id="ghost/x", runtime="custom-harness", family="ghost", serving=None
    )
    monkeypatch.setattr(_cat, "get_model", lambda _id: ghost)
    assert build_override(Selection(stt_id="ghost/x"))["services"] == {}


def test_describe_family_exception_falls_back_to_serving(monkeypatch) -> None:
    import factory.services.descriptor as _desc

    def boom(fam):
        raise RuntimeError("descriptor down")

    monkeypatch.setattr(_desc, "describe_family", boom)
    svc = build_override(Selection(stt_id=FASTER_WHISPER_ID))["services"][
        "faster-whisper"
    ]
    assert svc["image"]
    assert svc["ports"] == ["8019:8019"]


def test_host_port_error_falls_back_to_registry_ports(monkeypatch) -> None:
    import factory.ports as _ports

    def boom(fam):
        raise ValueError("bad override")

    monkeypatch.setattr(_ports, "host_port", boom)
    # Descriptor path falls back to desc.host_port.
    svc = build_override(Selection(stt_id=FASTER_WHISPER_ID))["services"][
        "faster-whisper"
    ]
    assert svc["ports"] == ["8019:8019"]
    # Serving-fallback path falls back to serving.host_port.
    import factory.services.descriptor as _desc

    monkeypatch.setattr(_desc, "describe_family", lambda fam: None)
    svc2 = build_override(Selection(stt_id=FASTER_WHISPER_ID))["services"][
        "faster-whisper"
    ]
    assert svc2["ports"] == ["8019:8019"]


def test_scalar_and_quote_branches() -> None:
    from factory.compose import _quote_str, _scalar

    assert _quote_str("") == '""'
    assert _scalar(None) == "null"
    assert _scalar(True) == "true"
    assert _scalar(False) == "false"
    assert _scalar(7) == "7"
    assert _scalar(0.5) == "0.5"
    assert _quote_str("trailing ") == '"trailing "'
    assert _quote_str("line1\nline2") == '"line1\\nline2"'
    # Backslash/quote escaping applies once quoting is triggered (here by ':').
    assert _quote_str("a:b\\c\"d") == '"a:b\\\\c\\"d"'


def test_dump_empty_and_nested_structures() -> None:
    assert "k: {}" in dump_compose_yaml({"k": {}})
    assert "k: []" in dump_compose_yaml({"k": []})
    text = dump_compose_yaml({"items": [{"a": 1}, {}]})
    assert "a: 1" in text
    assert "- {}" in text
    nested = dump_compose_yaml({"nested": [[1, 2], []]})
    assert "- []" in nested
    assert "- 1" in nested
    # Non-dict input is guarded to {} (the scalar emit branch is defensive).
    assert dump_compose_yaml([]) == "\n"


def test_write_override_relative_path_uses_cwd_dir(monkeypatch, tmp_path) -> None:
    """A bare filename (parent '.') skips mkdir and writes via the cwd."""
    monkeypatch.chdir(tmp_path)
    out = write_override(
        "compose.factory.yaml", Selection(stt_id=FASTER_WHISPER_ID)
    )
    assert out == "compose.factory.yaml"
    assert (tmp_path / "compose.factory.yaml").exists()


def test_write_override_mkdir_fallback(monkeypatch, tmp_path) -> None:
    from pathlib import Path as _Path

    def boom(self, *args, **kwargs):
        raise OSError("no mkdir")

    monkeypatch.setattr(_Path, "mkdir", boom)
    target = tmp_path / "compose.factory.yaml"
    out = write_override(target, Selection(stt_id=FASTER_WHISPER_ID))
    assert _Path(out).exists()
    assert "faster-whisper" in target.read_text(encoding="utf-8")


def test_write_override_failure_cleans_tmp(monkeypatch, tmp_path) -> None:
    import os as _os

    def boom(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(_os, "replace", boom)
    import pytest

    with pytest.raises(OSError, match="disk full"):
        write_override(
            tmp_path / "out.yaml", Selection(stt_id=FASTER_WHISPER_ID)
        )
    assert list(tmp_path.glob(".compose-*.tmp")) == []


# ---------------------------------------------------------------------------
# arch-debt P0: resolved deployment spec (device env, model id, api wiring)
# ---------------------------------------------------------------------------
def test_cpu_selection_does_not_inherit_cuda_defaults() -> None:
    sel = Selection(
        stt_id="Qwen/Qwen3-ASR-0.6B-hf",
        tts_id="Ekam/Libra-TTS",
        stt_device="cpu",
        tts_device="cpu",
    )
    override = build_override(sel)
    qwen = override["services"]["qwen3-asr"]
    libra = override["services"]["libra-tts"]
    assert qwen["environment"]["QWEN_ASR_DEVICE"] == "cpu"
    assert qwen["environment"]["QWEN_ASR_DTYPE"] == "float32"
    assert qwen["environment"]["QWEN_ASR_MODEL_ID"] == "Qwen/Qwen3-ASR-0.6B-hf"
    assert libra["environment"]["LIBRA_BACKEND"] == "onnx"
    assert "deploy" not in qwen and "deploy" not in libra
    # Custom-only: api wired via compose DNS, residents not emitted.
    assert "vllm" not in override["services"]
    assert "vllm-tts" not in override["services"]
    api = override["services"]["api"]
    import json as _json

    urls = _json.loads(api["environment"]["ENGINE_BASE_URLS"])
    assert urls["qwen3-asr"] == "http://qwen3-asr:8012"
    assert urls["libra-tts"] == "http://libra-tts:8005"
    text = dump_compose_yaml(override)
    assert "!override" in text


def test_cuda_selection_sets_cuda_env_and_gpu_reservation() -> None:
    sel = Selection(
        stt_id="Qwen/Qwen3-ASR-1.7B-hf",
        tts_id=None,
        stt_device="cuda",
    )
    override = build_override(sel)
    svc = override["services"]["qwen3-asr"]
    assert svc["environment"]["QWEN_ASR_DEVICE"] == "cuda"
    assert svc["environment"]["QWEN_ASR_DTYPE"] == "bfloat16"
    assert svc["environment"]["QWEN_ASR_MODEL_ID"] == "Qwen/Qwen3-ASR-1.7B-hf"
    assert "deploy" in svc


def test_granite_cpu_maps_dtype_float32() -> None:
    sel = Selection(
        stt_id="ibm-granite/granite-speech-5.0-470m-turboctc",
        stt_device="cpu",
        tts_id=None,
    )
    svc = build_override(sel)["services"]["granite-turboctc"]
    assert svc["environment"]["GRANITE_DEVICE"] == "cpu"
    assert svc["environment"]["GRANITE_DTYPE"] == "float32"


def test_mixed_pair_wires_only_selected_resident() -> None:
    sel = Selection(
        stt_id="Systran/faster-whisper-base",
        tts_id="Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
    )
    override = build_override(sel)
    assert "vllm" not in override["services"]
    assert override["services"]["vllm-tts"]["environment"]["MODEL"] == (
        "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice"
    )
    assert "faster-whisper" in override["services"]
    assert "api" in override["services"]


def test_default_pair_emits_no_api_override() -> None:
    sel = Selection(stt_id=VOXTRAL_ID, tts_id=QWEN06_ID)
    override = build_override(sel)
    assert set(override["services"]) == {"vllm", "vllm-tts"}
