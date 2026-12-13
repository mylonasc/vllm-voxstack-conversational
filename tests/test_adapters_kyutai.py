"""Tests for the Kyutai STT adapter (in-process fakes only)."""

from __future__ import annotations

import pytest

from app.adapters import get_stt_backend, list_stt_backends
from app.adapters.base import BackendError
from app.adapters.kyutai import KyutaiSTT

pytestmark = pytest.mark.anyio


async def test_registered_batch_only() -> None:
    backend = get_stt_backend(
        "kyutai-stt",
        base_url="http://x",
        model="kyutai/stt-1b-en_fr-trfs",
    )
    assert isinstance(backend, KyutaiSTT)
    info_rows = {row.name: row for row in list_stt_backends()}
    assert not info_rows["kyutai-stt"].supports_streaming
    caps = backend.capabilities()
    assert caps.license == "cc-by-4.0"
    assert "en" in caps.languages and "fr" in caps.languages
    assert caps.concurrency == "single-lane"
    assert caps.tasks == ("transcribe-batch",)


async def test_transcribe_text_passthrough() -> None:
    import httpx

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"text": "bonjour le monde", "language": "fr"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        backend = KyutaiSTT("http://x", "kyutai/stt-1b-en_fr-trfs", client=client)
        result = await backend.transcribe(b"\x00\x01" * 8000, language="fr")
    assert result.text == "bonjour le monde"
    assert result.language == "fr"


async def test_open_stream_unsupported() -> None:
    backend = KyutaiSTT("http://x", "m")
    with pytest.raises(BackendError):
        backend.open_stream()


def test_infer_backend_routes_kyutai() -> None:
    from app.adapters.registry import infer_stt_backend

    backend = infer_stt_backend("kyutai/stt-1b-en_fr-trfs", "http://x")
    assert isinstance(backend, KyutaiSTT)
