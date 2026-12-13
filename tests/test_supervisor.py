"""Tests for the in-container vLLM supervisor.

Covers argument construction, request validation, and — via
``test_supervisor_lifecycle.py`` with a fake ``vllm serve`` — the process
lifecycle (start → ready → restart → unload, state persistence, SIGKILL
fallback).
"""

from __future__ import annotations

import json

import pytest

from apps.supervisor.vllm_supervisor import (
    FAMILY_QWEN_TTS,
    FAMILY_VOXTRAL,
    LoadOptions,
    build_command,
    infer_family,
    normalize_family,
    validate_model,
)

DEFAULTS = {
    "model": "default/model",
    "model_family": "voxtral",
    "max_model_len": 8192,
    "kv_cache_memory_bytes": 0,
    "gpu_memory_utilization": 0.9,
    "compilation_config": {"cudagraph_mode": "PIECEWISE"},
    "extra_args": [],
}

QWEN_DEFAULTS = {
    "model": "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
    "model_family": "qwen3-tts",
    "max_model_len": 8192,
    "kv_cache_memory_bytes": 0,
    "gpu_memory_utilization": 0.9,
    "compilation_config": None,
    "extra_args": [],
}


def test_build_command_full() -> None:
    options = LoadOptions(
        model="org/model",
        model_family="voxtral",
        max_model_len=4096,
        kv_cache_memory_bytes=1024,
        gpu_memory_utilization=0.9,
        compilation_config={"cudagraph_mode": "PIECEWISE"},
        extra_args=["--enforce-eager"],
    )
    assert build_command(options, 8000) == [
        "vllm",
        "serve",
        "org/model",
        "--host",
        "0.0.0.0",
        "--port",
        "8000",
        "--tokenizer-mode",
        "mistral",
        "--max-model-len",
        "4096",
        "--kv-cache-memory-bytes",
        "1024",
        "--gpu-memory-utilization",
        "0.9",
        "--compilation_config",
        '{"cudagraph_mode": "PIECEWISE"}',
        "--enforce-eager",
    ]


def test_build_command_minimal_omits_optional_flags() -> None:
    command = build_command(LoadOptions(model="org/model"), 9000)
    assert command == [
        "vllm",
        "serve",
        "org/model",
        "--host",
        "0.0.0.0",
        "--port",
        "9000",
        "--tokenizer-mode",
        "mistral",
    ]


def test_build_command_qwen_tts_uses_omni_runtime() -> None:
    options = LoadOptions(
        model="Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
        model_family="qwen3-tts",
        max_model_len=4096,
        kv_cache_memory_bytes=2147483648,
        gpu_memory_utilization=0.15,
    )
    command = build_command(options, 8000)
    assert command[:8] == [
        "vllm",
        "serve",
        "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
        "--host",
        "0.0.0.0",
        "--port",
        "8000",
        "--omni",
    ]
    assert "--trust-remote-code" in command
    assert "--deploy-config" in command
    deploy = command[command.index("--deploy-config") + 1]
    assert deploy.endswith("qwen3_tts_fused_single_gpu.yaml")
    assert "--tokenizer-mode" not in command
    assert "--compilation_config" not in command
    # No global numeric flags: they are rejected for multi-stage pipelines.
    assert "--max-model-len" not in command
    assert "--kv-cache-memory-bytes" not in command
    assert "--gpu-memory-utilization" not in command
    overrides = json.loads(command[command.index("--stage-overrides") + 1])
    assert overrides == {
        "0": {
            "max_model_len": 4096,
            "kv_cache_memory_bytes": 2147483648,
            "gpu_memory_utilization": 0.15,
        }
    }


def test_build_command_qwen_tts_minimal_has_no_numeric_flags() -> None:
    options = LoadOptions(
        model="Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
        model_family="qwen3-tts",
    )
    command = build_command(options, 8000)
    assert "--stage-overrides" not in command
    assert "--max-model-len" not in command


def test_infer_family() -> None:
    assert infer_family("Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice") == FAMILY_QWEN_TTS
    assert infer_family("Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice") == FAMILY_QWEN_TTS
    assert infer_family("mistralai/Voxtral-Mini-4B-Realtime-2602") == FAMILY_VOXTRAL
    assert infer_family("org/other-model") == FAMILY_VOXTRAL


def test_normalize_family() -> None:
    assert normalize_family("auto", "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice") == FAMILY_QWEN_TTS
    assert normalize_family(None, "org/model") == FAMILY_VOXTRAL
    assert normalize_family("qwen3_tts", "org/model") == FAMILY_QWEN_TTS
    assert normalize_family("tts", "org/model") == FAMILY_QWEN_TTS
    assert normalize_family("voxtral", "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice") == FAMILY_VOXTRAL
    with pytest.raises(ValueError):
        normalize_family("unknown-family", "org/model")


def test_load_options_follow_model_id_across_families() -> None:
    options = LoadOptions.from_payload(
        {"model": "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice"}, DEFAULTS
    )
    assert options.model_family == "qwen3-tts"
    # The Voxtral cudagraph default must not leak into the Omni runtime.
    assert options.compilation_config is None

    back = LoadOptions.from_payload(
        {"model": "mistralai/Voxtral-Mini-4B-Realtime-2602"},
        {**DEFAULTS, "model": "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice"},
    )
    assert back.model_family == "voxtral"


def test_load_options_explicit_family_wins() -> None:
    options = LoadOptions.from_payload(
        {"model": "org/model", "model_family": "qwen3-tts"}, DEFAULTS
    )
    assert options.model_family == "qwen3-tts"
    assert options.as_dict()["model_family"] == "qwen3-tts"


@pytest.mark.parametrize(
    "model",
    [
        "mistralai/Voxtral-Mini-4B-Realtime-2602",
        "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
        "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
        "a",
        "org/model.v2_test-1",
    ],
)
def test_validate_model_accepts_huggingface_ids(model: str) -> None:
    validate_model(model)


@pytest.mark.parametrize(
    "model",
    [
        "",
        "bad model",
        "org/model/extra",
        "-leading",
        "org/../escape",
        "x" * 257,
    ],
)
def test_validate_model_rejects_invalid_ids(model: str) -> None:
    with pytest.raises(ValueError):
        validate_model(model)


def test_validate_model_respects_allow_list(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ADMIN_ALLOWED_MODELS", "org/one, org/two")
    validate_model("org/two")
    with pytest.raises(ValueError):
        validate_model("org/three")


def test_load_options_inherit_defaults() -> None:
    options = LoadOptions.from_payload({"model": "org/model"}, DEFAULTS)
    assert options.as_dict() == {
        "model": "org/model",
        "model_family": "voxtral",
        "max_model_len": 8192,
        "kv_cache_memory_bytes": 0,
        "gpu_memory_utilization": 0.9,
        "compilation_config": {"cudagraph_mode": "PIECEWISE"},
        "extra_args": [],
    }


def test_load_options_override_and_disable_compilation() -> None:
    options = LoadOptions.from_payload(
        {
            "model": "org/model",
            "max_model_len": 1024,
            "kv_cache_memory_bytes": 2048,
            "gpu_memory_utilization": 0.5,
            "compilation_config": None,
            "extra_args": ["--enforce-eager"],
        },
        DEFAULTS,
    )
    assert options.max_model_len == 1024
    assert options.kv_cache_memory_bytes == 2048
    assert options.gpu_memory_utilization == 0.5
    assert options.compilation_config is None
    assert options.extra_args == ["--enforce-eager"]


def test_qwen_defaults_have_no_compilation() -> None:
    options = LoadOptions.from_payload(
        {"model": "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"}, QWEN_DEFAULTS
    )
    assert options.model_family == "qwen3-tts"
    assert options.compilation_config is None


@pytest.mark.parametrize(
    "payload",
    [
        {"model": "org/model", "max_model_len": 1},
        {"model": "org/model", "max_model_len": 2_000_000},
        {"model": "org/model", "kv_cache_memory_bytes": -1},
        {"model": "org/model", "gpu_memory_utilization": 0.01},
        {"model": "org/model", "gpu_memory_utilization": 1.5},
        {"model": "org/model", "gpu_memory_utilization": "lots"},
        {"model": "org/model", "compilation_config": "nope"},
        {"model": "org/model", "extra_args": "--enforce-eager"},
        {"model": "org/model", "extra_args": ["--port"]},
        {"model": "org/model", "extra_args": ["--port=9000"]},
        {"model": "org/model", "extra_args": ["--omni"]},
        {"model": "org/model", "extra_args": [""]},
        {"model": "org/model", "model_family": "unknown"},
    ],
)
def test_load_options_reject_out_of_bounds(payload: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        LoadOptions.from_payload(payload, DEFAULTS)
