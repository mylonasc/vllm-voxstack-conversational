"""S02: factory compat merge + voice/language validation."""

from __future__ import annotations

from factory.compat import (
    CAPABILITY_KEYS,
    effective_capabilities,
    merge_capabilities,
    validate_language,
    validate_voice,
)
from factory.spec import ModelSpec


def _keys() -> set[str]:
    return set(CAPABILITY_KEYS)


def test_merge_has_all_keys_and_defaults() -> None:
    out = merge_capabilities({}, {}, "m1")
    assert _keys() <= set(out.keys()), out.keys()
    assert out["id"] == "m1"
    assert out["version"] == "0.2"


def test_merge_empty_safe_none() -> None:
    out = merge_capabilities(None, None, "m2")  # type: ignore[arg-type]
    assert out["id"] == "m2"
    assert out["version"] == "0.2"
    assert out["voices"] == []
    assert out["languages"] == []


def test_merge_id_precedence() -> None:
    assert merge_capabilities({"id": "a"}, {"id": "f"}, "m")["id"] == "a"
    assert merge_capabilities({}, {"id": "f"}, "m")["id"] == "f"
    assert merge_capabilities({}, {}, "m")["id"] == "m"


def test_merge_tasks_union_preserves_order() -> None:
    out = merge_capabilities({"tasks": ["a", "b"]}, {"tasks": ["b", "c"]}, "m")
    assert out["tasks"] == ["a", "b", "c"]


def test_merge_file_precedence_when_non_empty() -> None:
    adapter = {
        "voices": ["ava"],
        "languages": ["en"],
        "extras": ["style"],
        "license": "mit",
        "concurrency": "shared-server",
    }
    file_caps = {
        "voices": ["bob"],
        "languages": ["de"],
        "extras": ["chunk_ms"],
        "license": "apache-2.0",
        "concurrency": "single-lane",
    }
    out = merge_capabilities(adapter, file_caps, "m")
    assert out["voices"] == ["bob"]
    assert out["languages"] == ["de"]
    assert out["extras"] == ["chunk_ms"]
    assert out["license"] == "apache-2.0"
    assert out["concurrency"] == "single-lane"


def test_merge_adapter_fallback_when_file_empty() -> None:
    adapter = {
        "voices": ["ava"],
        "languages": ["en"],
        "extras": ["style"],
        "license": "mit",
        "concurrency": "shared-server",
    }
    out = merge_capabilities(adapter, {}, "m")
    assert out["voices"] == ["ava"]
    assert out["languages"] == ["en"]
    assert out["extras"] == ["style"]
    assert out["license"] == "mit"
    assert out["concurrency"] == "shared-server"


def test_voice_ok_empty_and_catalog_match() -> None:
    assert validate_voice({"voices": ["Ava", "Bob"]}, None) is None
    assert validate_voice({"voices": ["Ava", "Bob"]}, "") is None
    assert validate_voice({"voices": []}, "anything") is None
    assert validate_voice({"voices": ["Ava"]}, "ava") is None
    assert validate_voice({"voices": ["Ava"]}, "AVA") is None


def test_voice_unknown() -> None:
    caps = {"voices": ["ava"], "voice_ref_kinds": ["name"], "voice_cloning": False}
    assert validate_voice(caps, "bob") == "invalid_voice"


def test_voice_clone_allowed() -> None:
    caps = {
        "voices": ["ava"],
        "voice_cloning": True,
        "voice_ref_kinds": ["name", "clone"],
    }
    assert validate_voice(caps, "clone:ref123") is None


def test_voice_clone_denied_no_flag() -> None:
    caps = {
        "voices": ["ava"],
        "voice_cloning": False,
        "voice_ref_kinds": ["name", "clone"],
    }
    assert validate_voice(caps, "clone:ref123") == "invalid_voice"


def test_voice_clone_denied_no_kind() -> None:
    caps = {
        "voices": ["ava"],
        "voice_cloning": True,
        "voice_ref_kinds": ["name"],
    }
    assert validate_voice(caps, "clone:ref123") == "invalid_voice"


def test_voice_audio_kind_allowed() -> None:
    caps = {"voices": ["ava"], "voice_ref_kinds": ["audio", "name"]}
    assert validate_voice(caps, "hf://org/user/wav") is None
    assert validate_voice(caps, "/tmp/ref.wav") is None
    assert validate_voice(caps, "./ref.mp3") is None
    assert validate_voice(caps, "speaker.flac") is None


def test_voice_audio_kind_denied() -> None:
    caps = {"voices": ["ava"], "voice_ref_kinds": ["name"]}
    assert validate_voice(caps, "hf://org/user/wav") == "invalid_voice"
    assert validate_voice(caps, "/tmp/ref.wav") == "invalid_voice"
    assert validate_voice(caps, "speaker.wav") == "invalid_voice"


def test_language_ok_and_unsupported() -> None:
    assert validate_language({"languages": ["en"]}, None) is None
    assert validate_language({"languages": []}, "fr") is None
    assert validate_language({"languages": ["en", "de"]}, "de") is None
    assert (
        validate_language({"languages": ["en", "de"]}, "fr")
        == "unsupported_language"
    )


def test_effective_capabilities_modelspec_and_dict() -> None:
    m = ModelSpec(
        id="kyutai/pocket-tts",
        role="tts",
        runtime="custom-harness",
        family="pocket-tts",
        capabilities={"voices": ["alba"], "languages": []},
        capability_id="pocket/pocket-tts",
    )
    out = effective_capabilities(m)
    assert _keys() <= set(out.keys())
    assert out["voices"] == ["alba"]
    assert out["id"] in {"kyutai/pocket-tts", "pocket/pocket-tts"}

    d = {"id": "x/y", "capabilities": {"voices": ["z"]}, "capability_id": "x/y"}
    out2 = effective_capabilities(d)
    assert out2["voices"] == ["z"]
    assert out2["id"] == "x/y"

    # Empty capabilities still get id filled.
    m2 = ModelSpec(id="a/b", role="stt", runtime="vllm", family="voxtral")
    out3 = effective_capabilities(m2)
    assert out3["id"] == "a/b"
    assert out3["version"] == "0.2"
