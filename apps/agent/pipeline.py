"""Pipecat voice pipeline: gateway STT -> OpenAI gpt-4o -> gateway TTS.

One pipeline runs per WebSocket connection::

    microphone -> VoxStackSTTService -> user aggregator -> OpenAI LLM
        -> VoxStackTTSService -> speaker

Turn detection comes from the Silero VAD analyzer (ONNX, CPU); each speech
segment is transcribed with one gateway batch call, and each LLM sentence is
synthesized with one gateway TTS call.
"""

from __future__ import annotations

import logging

from fastapi import WebSocket
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.frames.frames import LLMRunFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.services.openai.responses.llm import OpenAIResponsesLLMService
from pipecat.transports.websocket.fastapi import (
    FastAPIWebsocketParams,
    FastAPIWebsocketTransport,
)
from pipecat.workers.runner import WorkerRunner

from .capabilities import SessionSpeech
from .config import AgentSettings
from .observe import SessionObserver
from .services import RawPcmSerializer, VoxStackSTTService, VoxStackTTSService

logger = logging.getLogger(__name__)


def create_services(settings: AgentSettings, speech: SessionSpeech | None = None):
    """Build the STT / LLM / TTS services for one session."""

    stt = VoxStackSTTService(settings, target=speech.stt if speech else None)
    llm = OpenAIResponsesLLMService(
        api_key=settings.openai_api_key,
        settings=OpenAIResponsesLLMService.Settings(
            model=settings.openai_model,
            system_instruction=settings.system_prompt,
        ),
    )
    tts = VoxStackTTSService(settings, voice=speech.voice if speech else None, target=speech.tts if speech else None)
    return stt, llm, tts


async def run_voice_session(
    websocket: WebSocket,
    settings: AgentSettings,
    session_id: str | None = None,
    *,
    speech: SessionSpeech | None = None,
) -> None:
    """Run a full voice pipeline on an already-accepted WebSocket."""

    transport = FastAPIWebsocketTransport(
        websocket,
        params=FastAPIWebsocketParams(
            audio_in_enabled=True,
            audio_in_sample_rate=settings.sample_rate,
            audio_in_channels=1,
            audio_out_enabled=True,
            audio_out_sample_rate=settings.sample_rate,
            audio_out_channels=1,
            serializer=RawPcmSerializer(sample_rate=settings.sample_rate),
        ),
    )

    stt, llm, tts = create_services(settings, speech)

    context = LLMContext()
    user_aggregator, assistant_aggregator = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(vad_analyzer=SileroVADAnalyzer()),
    )

    pipeline = Pipeline(
        [
            transport.input(),
            stt,
            user_aggregator,
            llm,
            tts,
            transport.output(),
            assistant_aggregator,
        ]
    )
    task = PipelineWorker(
        pipeline,
        observers=[SessionObserver(session_id)] if session_id else [],
    )
    runner = WorkerRunner()

    @transport.event_handler("on_client_connected")
    async def on_client_connected(transport, client) -> None:  # noqa: ANN001, ANN202, ARG001
        logger.info("Agent client connected; greeting")
        context.add_message(
            {
                "role": "developer",
                "content": "Greet the caller briefly in English and ask how you can help.",
            }
        )
        await task.queue_frames([LLMRunFrame()])

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, client) -> None:  # noqa: ANN001, ANN202, ARG001
        logger.info("Agent client disconnected; stopping pipeline")
        await runner.cancel()

    await runner.add_workers(task)
    await runner.run()
