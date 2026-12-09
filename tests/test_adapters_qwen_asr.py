"""Tests for the Qwen3-ASR adapter (in-process fakes only)."""

from __future__ import annotations

import pytest

from app.adapters import get_stt_backend, list_stt_backends
from app.adapters.base import BackendError
from app.adapters.qwen_asr import Qwen3ASRSTT

pytestmark = pytest.mark.anyio


async def test_registered_batch_only_with_prompt() -> None:
    backend = get_stt_backend(
        "qwen3-asr",
        base_url="http://x",
        model="Qwen/Qwen3-ASR-0.6B-hf",
        prompt="Vocabulary: Quilter.",
    )
    assert isinstance(backend, Qwen3ASRSTT)
    assert backend._prompt == "Vocabulary: Quilter."
    info = {row.name: row for row in list_stt_backends()}["qwen3-asr"]
    assert not info.supports_streaming
    assert not info.supports_word_timestamps


async def test_prompt_forwarded_to_server() -> None:
    import httpx

    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["has_prompt"] = b"Quilter" in request.content
        return httpx.Response(200, json={"text": "hi"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        backend = Qwen3ASRSTT(
            "http://x", "m", prompt="Vocabulary: Quilter.", client=client
        )
        result = await backend.transcribe(b"\x00\x00" * 8000)
    assert result.text == "hi"
    assert seen["has_prompt"]


async def test_open_stream_unsupported() -> None:
    backend = Qwen3ASRSTT("http://x", "m")
    with pytest.raises(BackendError):
        backend.open_stream()
