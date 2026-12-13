"""Adapter for Kyutai STT behind a batch HTTP endpoint.

kyutai/stt-1b-en_fr (CC-BY-4.0, ~1B, EN+FR, 0.5s text-stream delay,
semantic VAD) is a streaming-native delayed-streams model (Mimi codec at
12.5 Hz + Moshi-style decoder). The companion 2.6b-en sibling is EN-only,
~2.6B with a 2.5s delay — an accuracy anchor, not the realtime pick.
Transformers-native via kyutai/stt-1b-en_fr-trfs
(``KyutaiSpeechToTextForConditionalGeneration``); there is no official
server, so ``engines/kyutai-stt/server.py`` wraps ``generate`` in the
OpenAI ``POST /v1/audio/transcriptions`` contract this adapter speaks.

Batch first (``supports_streaming=False``): the gateway resamples to
16 kHz PCM and the server upsamples to the native 24 kHz. A realtime
``open_stream`` session (incremental input, revisable deltas) is future
work gated on an EIFN-03 parity run — the capability record says what
this endpoint does today.
"""

from __future__ import annotations

from app.adapters.base import CapabilityRecord
from app.adapters.openai_audio import OpenAITranscriptionsSTT


class KyutaiSTT(OpenAITranscriptionsSTT):
    """Kyutai delayed-streams STT served batch (EN+FR, 24 kHz native)."""

    name = "kyutai-stt"
    supports_streaming = False
    supports_word_timestamps = False

    def capabilities(self) -> CapabilityRecord:
        return CapabilityRecord(
            id=f"kyutai/{self._model}",
            tasks=("transcribe-batch",),
            input_streaming="complete",
            output_streaming="buffered",
            partials="none",
            turn_ownership="external",
            timestamps="none",
            languages=("en", "fr"),
            concurrency="single-lane",
            queue_depth=4,
            session_affinity=False,
            transports=("http",),
            license="cc-by-4.0",
            extras=(),
            provenance={"model": "kyutai/stt-1b-en_fr-trfs"},
        )
