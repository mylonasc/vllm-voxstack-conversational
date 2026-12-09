from __future__ import annotations

from app.auth import (
    constant_time_equals,
    extract_openai_key,
    parse_subprotocols,
)
from app.config import Settings


def make_settings(**overrides) -> Settings:
    values = {"_env_file": None}
    values.update(overrides)
    return Settings(**values)


def test_http_base_url_is_normalised() -> None:
    settings = make_settings(vllm_base_url="http://localhost:8000///")
    assert settings.vllm_base_url == "http://localhost:8000"
    assert settings.upstream_http_url("health") == "http://localhost:8000/health"


def test_ws_url_from_http() -> None:
    settings = make_settings(
        vllm_base_url="http://localhost:8000",
        vllm_realtime_path="v1/realtime",
    )
    assert settings.upstream_ws_url() == "ws://localhost:8000/v1/realtime"
    assert (
        settings.upstream_ws_url("mistralai/Voxtral Mini")
        == "ws://localhost:8000/v1/realtime?model=mistralai%2FVoxtral+Mini"
    )


def test_ws_url_from_https_with_base_path() -> None:
    settings = make_settings(
        vllm_base_url="https://example.test/proxy/",
        vllm_realtime_path="/v1/realtime",
    )
    assert (
        settings.upstream_ws_url()
        == "wss://example.test/proxy/v1/realtime"
    )


def test_cors_origins() -> None:
    assert make_settings(cors_origins="*").cors_origin_list == ["*"]
    assert make_settings(
        cors_origins="https://a.test, https://b.test ,"
    ).cors_origin_list == ["https://a.test", "https://b.test"]


def test_log_level_is_upper_cased() -> None:
    assert make_settings(log_level="debug").log_level == "DEBUG"


def test_served_model_env_aliases(monkeypatch) -> None:
    monkeypatch.delenv("MODEL", raising=False)
    monkeypatch.delenv("VOXTRAL_MODEL", raising=False)
    monkeypatch.delenv("SERVED_MODEL", raising=False)
    assert make_settings().served_model == "mistralai/Voxtral-Mini-4B-Realtime-2602"

    monkeypatch.setenv("MODEL", "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice")
    assert (
        make_settings().served_model == "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice"
    )

    # Legacy VOXTRAL_MODEL name keeps working when MODEL is unset.
    monkeypatch.delenv("MODEL", raising=False)
    monkeypatch.setenv("VOXTRAL_MODEL", "org/legacy-model")
    assert make_settings().served_model == "org/legacy-model"


def test_voxtral_model_property_is_alias() -> None:
    settings = make_settings(served_model="org/model")
    assert settings.voxtral_model == "org/model"
    assert settings.current_model() == "org/model"


def test_tts_base_url_falls_back_to_stt_engine() -> None:
    settings = make_settings(vllm_base_url="http://localhost:8000/")
    assert settings.tts_base_url() == "http://localhost:8000"
    assert (
        settings.tts_http_url("v1/audio/speech")
        == "http://localhost:8000/v1/audio/speech"
    )


def test_tts_base_url_uses_dedicated_engine_when_set() -> None:
    settings = make_settings(
        vllm_base_url="http://localhost:8000",
        vllm_tts_base_url="http://tts:8000/",
    )
    assert settings.tts_http_url("/v1/audio/speech") == "http://tts:8000/v1/audio/speech"


def test_current_tts_model_prefers_tts_state_file(tmp_path) -> None:
    state = tmp_path / "state-tts.json"
    state.write_text('{"model": "org/tts-model"}')
    settings = make_settings(admin_state_file_tts=str(state))
    assert settings.current_tts_model() == "org/tts-model"


def test_current_tts_model_falls_back_to_stt_model() -> None:
    settings = make_settings(served_model="org/stt-model")
    assert settings.current_tts_model() == "org/stt-model"


class _FakeWebSocket:
    def __init__(self, header: str) -> None:
        self.headers = {"sec-websocket-protocol": header}


def test_parse_subprotocols() -> None:
    websocket = _FakeWebSocket("realtime, openai-insecure-api-key.secret ,")
    assert parse_subprotocols(websocket) == [
        "realtime",
        "openai-insecure-api-key.secret",
    ]


def test_extract_openai_key() -> None:
    protocols = ["realtime", "openai-insecure-api-key.sk-123"]
    assert extract_openai_key(protocols) == "sk-123"
    assert extract_openai_key(["realtime"]) is None


def test_constant_time_equals() -> None:
    assert constant_time_equals("abc", "abc") is True
    assert constant_time_equals("abc", "abd") is False
