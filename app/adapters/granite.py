"""Adapter for Granite Speech TurboCTC behind a batch HTTP endpoint.

ibm-granite/granite-speech-5.0-470m-turboctc (Apache-2.0) is a 470M CTC
model served via Transformers (``AutoModelForCTC``) — there is no official
server.  The spike (``spikes/004-granite-stt/server.py``) wraps greedy CTC
decoding in the OpenAI ``POST /v1/audio/transcriptions`` contract, which
this adapter speaks.  Chunked streaming / word timestamps (audio.cpp) are
future work: the capability flags say what this endpoint does today.
"""

from __future__ import annotations

from app.adapters.base import CapabilityRecord
from app.adapters.openai_audio import OpenAITranscriptionsSTT


class GraniteCTCSTT(OpenAITranscriptionsSTT):
    """Granite TurboCTC batch STT (greedy CTC, punctuated, 7 languages)."""

    name = "granite-ctc"
    supports_streaming = False
    supports_word_timestamps = False

    def capabilities(self) -> CapabilityRecord:
        return CapabilityRecord(
            id=f"granite/{self._model}",
            tasks=("transcribe-batch",),
            input_streaming="complete",
            output_streaming="buffered",
            partials="none",
            turn_ownership="external",
            timestamps="none",
            languages=("en", "de", "es", "fr", "it", "pt", "nl"),
            concurrency="shared-server",
            transports=("http",),
            license="apache-2.0",
            extras=(),
            provenance={"model": "ibm-granite/granite-speech-5.0-470m-turboctc"},
        )
