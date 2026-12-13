"""S03: factory drivers build commands byte-identical to the supervisor."""

from __future__ import annotations

import pytest

from apps.supervisor.vllm_supervisor import LoadOptions
from apps.supervisor.vllm_supervisor import build_command as direct_build
from factory.catalog import get_model
from factory.runtimes import VllmDriver, VllmOmniDriver, get_driver

VOXTRAL_ID = "mistralai/Voxtral-Mini-4B-Realtime-2602"
QWEN_ID = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
GRANITE_ID = "ibm-granite/granite-speech-5.0-470m-turboctc"


def test_get_driver_routing() -> None:
    assert isinstance(get_driver("vllm"), VllmDriver)
    assert isinstance(get_driver("vllm-omni"), VllmOmniDriver)
    assert get_driver("vllm").name == "vllm"
    assert get_driver("vllm-omni").name == "vllm-omni"

    voxtral = get_model(VOXTRAL_ID)
    qwen = get_model(QWEN_ID)
    assert voxtral is not None and qwen is not None
    assert isinstance(get_driver(voxtral), VllmDriver)
    assert isinstance(get_driver(qwen), VllmOmniDriver)
    # RuntimeDriver protocol shape (Protocol is not runtime-checkable).
    for driver in (get_driver(voxtral), get_driver(qwen)):
        assert isinstance(driver.name, str)
        assert callable(driver.validate)
        assert callable(driver.build_command)
        assert callable(driver.supervisor_payload)


def test_get_driver_unknown_runtimes_raise() -> None:
    granite = get_model(GRANITE_ID)
    assert granite is not None
    with pytest.raises(ValueError):
        get_driver("custom-harness")
    with pytest.raises(ValueError):
        get_driver("external-api")
    with pytest.raises(ValueError):
        get_driver("no-such-runtime")
    with pytest.raises(ValueError):
        get_driver(granite)


def test_voxtral_default_byte_identical() -> None:
    spec = get_model(VOXTRAL_ID)
    assert spec is not None
    driver = get_driver(spec)
    got = driver.build_command(spec)
    expected = direct_build(
        LoadOptions(
            model=spec.id,
            model_family="voxtral",
            max_model_len=8192,
            kv_cache_memory_bytes=0,
            gpu_memory_utilization=0.60,
            compilation_config={"cudagraph_mode": "PIECEWISE"},
            extra_args=[],
        ),
        port=8000,
    )
    assert got == expected
    assert driver.supervisor_payload(spec) == LoadOptions(
        model=spec.id,
        model_family="voxtral",
        max_model_len=8192,
        kv_cache_memory_bytes=0,
        gpu_memory_utilization=0.60,
        compilation_config={"cudagraph_mode": "PIECEWISE"},
        extra_args=[],
    ).as_dict()


def test_qwen_default_byte_identical() -> None:
    spec = get_model(QWEN_ID)
    assert spec is not None
    driver = get_driver(spec)
    got = driver.build_command(spec)
    expected = direct_build(
        LoadOptions(
            model=spec.id,
            model_family="qwen3-tts",
            max_model_len=4096,
            kv_cache_memory_bytes=1073741824,
            gpu_memory_utilization=0.18,
            compilation_config=None,
            extra_args=[],
        ),
        port=8000,
    )
    assert got == expected
    # Omni runtime flags come through the supervisor, not reimplemented.
    assert "--omni" in got
    assert "--trust-remote-code" in got
    assert "--deploy-config" in got
    assert driver.supervisor_payload(spec)["model_family"] == "qwen3-tts"


def test_override_max_model_len_and_extra_args_passthrough() -> None:
    voxtral = get_model(VOXTRAL_ID)
    qwen = get_model(QWEN_ID)
    assert voxtral is not None and qwen is not None

    overrides = {"max_model_len": 2048, "extra_args": ["--enforce-eager"]}
    got_vllm = get_driver(voxtral).build_command(voxtral, overrides)
    want_vllm = direct_build(
        LoadOptions(
            model=voxtral.id,
            model_family="voxtral",
            max_model_len=2048,
            kv_cache_memory_bytes=0,
            gpu_memory_utilization=0.60,
            compilation_config={"cudagraph_mode": "PIECEWISE"},
            extra_args=["--enforce-eager"],
        ),
        port=8000,
    )
    assert got_vllm == want_vllm
    assert got_vllm[-1] == "--enforce-eager"

    got_omni = get_driver(qwen).build_command(qwen, overrides)
    want_omni = direct_build(
        LoadOptions(
            model=qwen.id,
            model_family="qwen3-tts",
            max_model_len=2048,
            kv_cache_memory_bytes=1073741824,
            gpu_memory_utilization=0.18,
            compilation_config=None,
            extra_args=["--enforce-eager"],
        ),
        port=8000,
    )
    assert got_omni == want_omni
    assert got_omni[-1] == "--enforce-eager"


def test_validate() -> None:
    voxtral = get_model(VOXTRAL_ID)
    qwen = get_model(QWEN_ID)
    granite = get_model(GRANITE_ID)
    assert voxtral is not None and qwen is not None and granite is not None

    assert VllmDriver().validate(voxtral) == []
    assert VllmOmniDriver().validate(qwen) == []

    # Wrong family / runtime for each driver must report errors.
    assert VllmDriver().validate(qwen) != []
    assert VllmOmniDriver().validate(voxtral) != []
    assert VllmDriver().validate(granite) != []
    assert VllmOmniDriver().validate(granite) != []
    assert any(
        "runtime" in e or "family" in e for e in VllmDriver().validate(qwen)
    )
