"""Capability-based routing tests (no models, no network).

Registry inference/matching plus the agent's voice resolution. The gateway
HTTP surface (/v1/models, pre-dispatch rejection, /ready) is covered by
tests/test_gateway_routing.py under TestClient in CI.
"""

from __future__ import annotations

import httpx
import pytest

from app.adapters.base import CapabilityRecord
from app.adapters.cohere import CohereTranscribeBackend
from app.adapters.granite import GraniteCTCSTT
from app.adapters.libra import LibraTTSAdapter
from app.adapters.nemotron import NemotronStreamingSTT
from app.adapters.openai_audio import OpenAISpeechTTS, OpenAITranscriptionsSTT
from app.adapters.pocket import PocketTTSAdapter
from app.adapters.qwen_asr import Qwen3ASRSTT
from app.adapters.qwen_tts import Qwen3TTSBackend
from app.adapters.registry import (
    infer_stt_backend,
    infer_tts_backend,
    match_capabilities,
)
from app.adapters.voxtral import VoxtralRealtimeSTT
from app.adapters.whisper import FasterWhisperSTT

pytestmark = pytest.mark.anyio


def test_infer_stt_by_family() -> None:
    assert isinstance(
        infer_stt_backend("CohereLabs/cohere-transcribe-2.0-vllm", base_url="http://x"),
        CohereTranscribeBackend,
    )
    assert isinstance(
        infer_stt_backend("nvidia/nemotron-speech-streaming-en-0.6b", base_url="http://x"),
        NemotronStreamingSTT,
    )
    assert isinstance(
        infer_stt_backend("ibm-granite/granite-speech-5.0-470m", base_url="http://x"),
        GraniteCTCSTT,
    )
    assert isinstance(
        infer_stt_backend("Qwen/Qwen3-ASR-1.7B-hf", base_url="http://x"), Qwen3ASRSTT
    )
    assert isinstance(
        infer_stt_backend("Systran/faster-whisper-base", base_url="http://x"),
        FasterWhisperSTT,
    )
    assert isinstance(
        infer_stt_backend("mistralai/Voxtral-Mini-4B", base_url="http://x"),
        VoxtralRealtimeSTT,
    )
    assert isinstance(
        infer_stt_backend("some/future-model", base_url="http://x"),
        OpenAITranscriptionsSTT,
    )


def test_infer_tts_by_family() -> None:
    assert isinstance(
        infer_tts_backend("Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice", base_url="http://x"),
        Qwen3TTSBackend,
    )
    assert isinstance(
        infer_tts_backend("Ekam/Libra-TTS", base_url="http://x"), LibraTTSAdapter
    )
    assert isinstance(
        infer_tts_backend("kyutai/pocket-tts", base_url="http://x"), PocketTTSAdapter
    )
    assert isinstance(
        infer_tts_backend("some/future-voice", base_url="http://x"), OpenAISpeechTTS
    )


def test_match_capabilities_selects_by_task_and_attrs() -> None:
    records = [
        CapabilityRecord(
            id="a", tasks=("transcribe-streaming",), partials="revised",
            transports=("websocket",), turn_ownership="external",
        ),
        CapabilityRecord(
            id="b", tasks=("synthesize",), output_streaming="generation-streaming",
            transports=("http",), turn_ownership="external",
        ),
        CapabilityRecord(
            id="c", tasks=("synthesize",), output_streaming="buffered",
            transports=("http",), turn_ownership="model",
        ),
    ]
    picked = match_capabilities(
        records, "synthesize", output_streaming="generation-streaming"
    )
    assert [r.id for r in picked] == ["b"]
    assert match_capabilities(records, "transcribe-batch") == []
    assert {r.id for r in match_capabilities(records, "synthesize", transports="http")} == {"b", "c"}


async def test_agent_voice_resolution_and_fetch() -> None:
    from apps.agent.capabilities import fetch_engine_capabilities, resolve_tts_voice

    assert resolve_tts_voice("ryan", ["ryan", "vivian"]) == "ryan"
    assert resolve_tts_voice("RYAN", ["ryan"]) == "ryan"
    assert resolve_tts_voice("gone", []) == "gone"
    assert resolve_tts_voice("gone", ["ryan"]) == "ryan"
    assert resolve_tts_voice("clone:abc", ["ryan"], cloning_ok=True) == "clone:abc"
    assert resolve_tts_voice("clone:abc", ["ryan"]) == "ryan"

    body = {
        "object": "list",
        "data": [
            {"id": "m", "capabilities": {
                "tasks": ["transcribe-streaming"], "voices": [],
            }},
            {"id": "t", "capabilities": {
                "tasks": ["synthesize"], "voices": ["alba"],
            }},
        ],
    }

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/models"
        return httpx.Response(200, json=body)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        found = await fetch_engine_capabilities("http://gw:8100", client)
    assert found["stt"]["tasks"] == ["transcribe-streaming"]
    assert found["tts"]["voices"] == ["alba"]


async def test_agent_voices_follow_the_active_gateway_binding() -> None:
    from apps.agent.capabilities import active_tts_capabilities, select_default_voice
    from apps.agent.config import AgentSettings

    resident = {"id": "qwen3-tts", "role": "tts", "model": "qwen", "status": "ready",
                "default": False, "capabilities": {"voices": ["ryan"]}}
    custom = {"id": "libra-tts", "role": "tts", "model": "Ekam/Libra-TTS", "status": "ready",
              "default": True, "capabilities": {"voices": ["aliya", "nina"]}}
    settings = AgentSettings(gateway_base_url="http://gw:8100", gateway_api_key="local-test",
                             tts_voice="nina", _env_file=None)

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/engines"
        assert request.headers["authorization"] == "Bearer local-test"
        return httpx.Response(200, json={"data": [resident, custom]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        voices = (await active_tts_capabilities(settings, client))["voices"]
        assert select_default_voice(settings, voices) == "nina"
        assert select_default_voice(settings.model_copy(update={"tts_voice": ""}), voices) == "aliya"
        assert select_default_voice(settings.model_copy(update={"tts_voice": "wrong"}), voices) is None
        pinned = settings.model_copy(update={"tts_model": "qwen"})
        assert await active_tts_capabilities(pinned, client) == {}  # do not fall back to another row
        external = settings.model_copy(update={"tts_url_override": "http://other/v1/audio/speech"})
        assert await active_tts_capabilities(external, client) == {}
        custom["status"] = "loading"
        assert await active_tts_capabilities(settings, client) == {}
        resident["default"], custom["default"] = True, False
        assert (await active_tts_capabilities(settings, client))["voices"] == ["ryan"]
    assert settings.tts_voice == "nina"


def test_session_bindings_are_independent_and_reject_stale_or_incompatible_choices() -> None:
    from apps.agent.capabilities import select_session_speech, speech_options
    from apps.agent.config import AgentSettings

    settings = AgentSettings(_env_file=None, tts_voice="ryan", voice_cloning=True)

    def engine(identifier, role, tasks, **values):
        return {"id": identifier, "role": role, "model": f"model/{identifier}", "status": "ready",
                "capabilities": {"tasks": tasks, "languages": values.pop("languages", ["en"]),
                                 "voices": values.pop("voices", [])}, **values}

    rows = [
        engine("qwen-asr", "stt", ["transcribe-batch"], default=True),
        engine("granite", "stt", ["transcribe-batch"], languages=["fr"]),
        engine("live-only", "stt", ["transcribe-streaming"]),
        engine("loading", "stt", ["transcribe-batch"], status="loading"),
        engine("qwen-tts", "tts", ["synthesize"], default=True, voices=["ryan", "Vivian"]),
        engine("libra", "tts", ["synthesize"], voices=["nina"], default_language="en"),
    ]
    options = speech_options(settings, rows)
    assert [item["id"] for item in options["stt"]] == ["qwen-asr", "granite"]
    first = select_session_speech(settings, options, voice="Vivian")
    second = select_session_speech(settings, options, stt_engine="granite", stt_language="fr",
                                   tts_engine="libra", voice="nina")
    assert (first.stt.engine, first.tts.model, first.voice) == ("qwen-asr", "model/qwen-tts", "Vivian")
    assert (second.stt.model, second.tts.language, second.voice) == ("model/granite", "en", "nina")
    assert settings.tts_voice == "ryan"
    for supplied, match in [
        ({"stt_engine": "loading"}, "No ready compatible STT"),
        ({"stt_engine": "qwen-asr", "stt_model": "previous-model"}, "no longer matches"),
        ({"stt_engine": "granite", "stt_language": "en"}, "Unsupported STT language"),
        ({"tts_engine": "libra", "voice": "ryan"}, "Unsupported TTS voice"),
        ({"voice": "clone:c1"}, "Unsupported TTS voice"),
    ]:
        with pytest.raises(ValueError, match=match):
            select_session_speech(settings, options, **supplied)

    pinned = settings.model_copy(update={"stt_model": "model/granite"})
    assert [item["id"] for item in speech_options(pinned, rows)["stt"]] == ["granite"]
    fixed = settings.model_copy(update={"tts_url_override": "http://fixed/v1/audio/speech"})
    assert select_session_speech(fixed, options).tts.engine is None
    with pytest.raises(ValueError, match="endpoint is fixed"):
        select_session_speech(fixed, options, tts_engine="libra", voice="nina")
