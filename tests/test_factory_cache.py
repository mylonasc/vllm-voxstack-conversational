"""Shared weight cache: VOXSTACK_HF_CACHE reference + mounts."""

from __future__ import annotations

from factory import cache
from factory.cache import (
    cache_env,
    cache_mount_args,
    cache_source,
    is_named_volume,
)


def test_default_is_named_volume(monkeypatch) -> None:
    monkeypatch.delenv("VOXSTACK_HF_CACHE", raising=False)
    assert cache_source() == "voxstack-hf-cache"
    assert is_named_volume() is True
    assert cache_mount_args() == ["-v", "voxstack-hf-cache:/cache/huggingface"]
    env = cache_env()
    assert env == {
        "HF_HOME": "/cache/huggingface",
        "HF_HUB_CACHE": "/cache/huggingface/hub",
    }


def test_host_path_bind(monkeypatch) -> None:
    monkeypatch.setenv("VOXSTACK_HF_CACHE", "/mnt/big/hf-cache")
    assert cache_source() == "/mnt/big/hf-cache"
    assert is_named_volume() is False
    assert cache_mount_args() == ["-v", "/mnt/big/hf-cache:/cache/huggingface"]
    assert cache.is_named_volume("data-vol") is True
    assert cache.is_named_volume("./rel") is False


def test_compose_declares_named_volume() -> None:
    from factory.compose import build_override
    from factory.controller import Selection

    sel = Selection(stt_id="Systran/faster-whisper-base", tts_id=None)
    override = build_override(sel)
    assert override["volumes"] == {"voxstack-hf-cache": {}}
    svc = override["services"]["faster-whisper"]
    assert svc["volumes"] == ["voxstack-hf-cache:/cache/huggingface"]


def test_compose_host_bind_has_no_top_level_volumes(monkeypatch) -> None:
    from factory.compose import build_override
    from factory.controller import Selection

    monkeypatch.setenv("VOXSTACK_HF_CACHE", "/mnt/big/hf-cache")
    override = build_override(
        Selection(stt_id="Systran/faster-whisper-base", tts_id=None)
    )
    assert "volumes" not in override
    svc = override["services"]["faster-whisper"]
    assert svc["volumes"] == ["/mnt/big/hf-cache:/cache/huggingface"]
