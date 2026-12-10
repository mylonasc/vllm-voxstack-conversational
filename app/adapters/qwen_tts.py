"""Qwen3-TTS adapter (vLLM-Omni serving, verified voice catalog).

Qwen3-TTS CustomVoice models run on the stack's vLLM-Omni base behind the
OpenAI ``POST /v1/audio/speech`` contract: buffered WAV vs SSE
(``stream: true``) with vLLM-Omni-specific base64-PCM framing. TTFA is
~15–27 ms streamed (true in-talker streaming) vs ~736 ms buffered.

Voice identity is the failure mode that took down the voice agent (spike
001, PR #22): unknown names fail server-side with a bare 400. This adapter
validates against the verified catalog *before* dispatch and raises
``invalid_voice`` instead.
"""

from __future__ import annotations

from collections.abc import AsyncIterator

from app.adapters.base import BackendError, CapabilityRecord, SynthesisChunk
from app.adapters.openai_audio import OpenAISpeechTTS

# Verified against Qwen3-TTS-12Hz-0.6B/1.7B-CustomVoice (case-insensitive).
# Jada, Luna, Chelsie, Yanran and friends return HTTP 400 server-side.
VERIFIED_VOICES = (
    "ryan",
    "vivian",
    "aiden",
    "serena",
    "dylan",
    "eric",
    "sohee",
)


class Qwen3TTSBackend(OpenAISpeechTTS):
    """Qwen3-TTS CustomVoice (buffered + native SSE streaming)."""

    name = "qwen3-tts"
    supports_streaming = True
    supports_voice_cloning = False
    voices = VERIFIED_VOICES

    def capabilities(self) -> CapabilityRecord:
        return CapabilityRecord(
            id=f"qwen3-tts/{self._model}",
            tasks=("synthesize",),
            input_streaming="complete",
            output_streaming="generation-streaming",
            partials="native",
            turn_ownership="external",
            voices=self.voices,
            voice_ref_kinds=("name",),
            concurrency="shared-server",
            transports=("http",),
            license="apache-2.0",
            extras=(),
            provenance={"model": "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice"},
        )

    async def synthesize(
        self,
        text: str,
        *,
        voice: str,
        language: str | None = None,
        extras: dict | None = None,
    ) -> AsyncIterator[SynthesisChunk]:
        # Pre-dispatch validation: the server answers unknown voices with a
        # bare 400 and an empty body, which previously muted the agent.
        catalog = {v.lower() for v in self.voices}
        if voice.lower() not in catalog:
            raise BackendError(
                f"unknown Qwen3-TTS voice: {voice!r} "
                f"(verified catalog: {', '.join(self.voices)})",
                code="invalid_voice",
            )
        async for chunk in super().synthesize(
            text, voice=voice, language=language, extras=extras
        ):
            yield chunk
