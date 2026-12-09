"""Tests for the Granite CTC adapter (in-process fakes only)."""

from __future__ import annotations

import pytest

from app.adapters import get_stt_backend, list_stt_backends
from app.adapters.base import BackendError
from app.adapters.granite import GraniteCTCSTT

pytestmark = pytest.mark.anyio


async def test_registered_batch_only() -> None:
    assert isinstance(
        get_stt_backend("granite-ctc", base_url="http://x", model="granite"),
        GraniteCTCSTT,
    )
    info = {row.name: row for row in list_stt_backends()}["granite-ctc"]
    assert not info.supports_streaming
    assert not info.supports_word_timestamps


async def test_batch_only_stream_refused() -> None:

    backend = GraniteCTCSTT("http://x", "granite")
    assert backend.supports_streaming is False
    with pytest.raises(BackendError):
        backend.open_stream()
