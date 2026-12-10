"""Cohere reference adapter tests: MockTransport only, no containers."""

from __future__ import annotations

import httpx
import pytest

from app.adapters.base import BackendError
from app.adapters.cohere import CohereTranscribeBackend
from app.adapters.registry import get_stt_backend

pytestmark = pytest.mark.anyio

WORDS = {
    "text": "hello world",
    "language": "en",
    "words": [
        {"word": "hello", "start": 0.0, "end": 0.4},
        {"word": "world", "start": 0.4, "end": 0.8},
    ],
}


def transport(payload: dict, status: int = 200, capture: dict | None = None):
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/audio/transcriptions"
        if capture is not None:
            capture["body"] = request.content.decode(errors="replace")
        return httpx.Response(status, json=payload)

    return httpx.MockTransport(handler)


async def test_verbose_words_and_language() -> None:
    seen: dict = {}
    async with httpx.AsyncClient(transport=transport(WORDS, capture=seen)) as client:
        backend = CohereTranscribeBackend("http://cohere:8000", "cohere", client=client)
        result = await backend.transcribe(b"\x00\x01" * 8000, language="en")
    assert result.text == "hello world"
    assert [w.text for w in result.words] == ["hello", "world"]
    assert "verbose_json" in seen["body"]


async def test_timestamp_granularities_extra() -> None:
    seen: dict = {}
    async with httpx.AsyncClient(transport=transport(WORDS, capture=seen)) as client:
        backend = CohereTranscribeBackend("http://cohere:8000", "cohere", client=client)
        await backend.transcribe(
            b"\x00\x01" * 8000, extras={"timestamp_granularities": "word"}
        )
    assert "timestamp_granularities" in seen["body"]


async def test_undeclared_extras_rejected() -> None:
    async with httpx.AsyncClient(transport=transport(WORDS)) as client:
        backend = CohereTranscribeBackend("http://cohere:8000", "cohere", client=client)
        with pytest.raises(BackendError) as exc:
            await backend.transcribe(b"\x00\x01" * 8000, extras={"chunk_ms": "80"})
    assert exc.value.code == "unsupported_capability"


@pytest.mark.parametrize(
    "status,code,retryable",
    [
        (400, "bad_audio", False),
        (413, "audio_too_long", False),
        (429, "engine_overloaded", True),
        (503, "engine_loading", True),
        (504, "upstream_timeout", True),
    ],
)
async def test_typed_errors(status: int, code: str, retryable: bool) -> None:
    async with httpx.AsyncClient(
        transport=transport({"error": "x"}, status=status)
    ) as client:
        backend = CohereTranscribeBackend("http://cohere:8000", "cohere", client=client)
        with pytest.raises(BackendError) as exc:
            await backend.transcribe(b"\x00\x01" * 8000)
    assert exc.value.code == code
    assert exc.value.retryable == retryable


async def test_capability_record_and_registry() -> None:
    backend = get_stt_backend("cohere-transcribe", base_url="http://x", model="cohere")
    assert isinstance(backend, CohereTranscribeBackend)
    record = backend.capabilities()
    assert record.tasks == ("transcribe-batch",)
    assert record.partials == "none"
    assert record.timestamps == "word"
    assert record.to_dict()["provenance"]["runtime"] == "vllm/vllm-openai:cohere-asr-v2"
