"""Curated model catalog for the VoxStack gateway.

The gateway fronts a single vLLM engine serving exactly one model at a time:
either a Voxtral streaming-ASR model (realtime transcription) or a Qwen3-TTS
CustomVoice model (speech synthesis through vLLM-Omni).  Entries with
``streaming=True`` are drop-in replacements for the realtime and batch STT
paths; entries with ``tts=True`` work with the gateway's ``/v1/audio/speech``
endpoint.  The remaining entries are shown so that operators understand why
they are not one-click loads.
"""

from __future__ import annotations

from typing import Any

_CATALOG: list[dict[str, Any]] = [
    {
        "id": "mistralai/Voxtral-Mini-4B-Realtime-2602",
        "label": "Voxtral Mini 4B Realtime 2602",
        "vendor": "Mistral AI",
        "family": "voxtral",
        "task": "streaming-asr",
        "parameters": "~4B",
        "license": "Apache-2.0",
        "languages": [
            "en",
            "fr",
            "es",
            "de",
            "ru",
            "zh",
            "ja",
            "it",
            "pt",
            "nl",
            "ar",
            "hi",
            "ko",
        ],
        "streaming": True,
        "tts": False,
        "community": False,
        "recommended": True,
        "notes": (
            "Default realtime model. Natively streaming with sub-500 ms delay "
            "and support for 13 languages."
        ),
    },
    {
        "id": "mistralai/Voxtral-Mini-4B-Realtime-Arabic",
        "label": "Voxtral Mini 4B Realtime Arabic",
        "vendor": "Mistral AI",
        "family": "voxtral",
        "task": "streaming-asr",
        "parameters": "~4.4B",
        "license": "Apache-2.0",
        "languages": ["ar"],
        "streaming": True,
        "tts": False,
        "community": False,
        "recommended": False,
        "notes": (
            "Arabic-focused fine-tune with the same streaming architecture as "
            "the default model. A drop-in replacement when the audio is Arabic."
        ),
    },
    {
        "id": "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
        "label": "Qwen3-TTS 1.7B CustomVoice",
        "vendor": "Qwen",
        "family": "qwen3-tts",
        "task": "text-to-speech",
        "parameters": "~1.7B",
        "license": "Apache-2.0",
        "languages": ["en", "zh"],
        "streaming": False,
        "tts": True,
        "community": False,
        "recommended": True,
        "notes": (
            "Predefined-voice TTS served through vLLM-Omni. Use the gateway's "
            "POST /v1/audio/speech with a 'voice' name; loading it replaces "
            "the STT model until Voxtral is reloaded."
        ),
    },
    {
        "id": "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
        "label": "Qwen3-TTS 0.6B CustomVoice",
        "vendor": "Qwen",
        "family": "qwen3-tts",
        "task": "text-to-speech",
        "parameters": "~0.6B",
        "license": "Apache-2.0",
        "languages": ["en", "zh"],
        "streaming": False,
        "tts": True,
        "community": False,
        "recommended": False,
        "notes": (
            "Smaller predefined-voice TTS with lower VRAM use and faster "
            "synthesis. Same /v1/audio/speech API as the 1.7B model."
        ),
    },
    {
        "id": "CohereLabs/cohere-transcribe-2.0-vllm",
        "label": "Cohere Transcribe 2.0 (vLLM)",
        "vendor": "Cohere",
        "family": "cohere-asr",
        "task": "offline-asr",
        "parameters": "~2B",
        "license": "Apache-2.0",
        "languages": [
            "en",
            "fr",
            "es",
            "de",
            "pt",
            "el",
            "nl",
            "pl",
            "it",
            "ar",
            "zh",
            "ja",
            "ko",
            "vi",
        ],
        "streaming": False,
        "tts": False,
        "community": False,
        "recommended": False,
        "notes": (
            "Open-weight batch ASR with word timestamps; benchmarked at 3.3% "
            "WER on this repo's FLEURS set (see docs/cohere-transcribe-benchmark.md). "
            "Needs the dedicated vLLM image (vllm/vllm-openai:cohere-asr-v2), "
            "not the stack's vLLM-Omni image, so it is not a one-click load: "
            "serve it on port 8005 and point the harness at it. CPU fallback "
            "via CrispASR GGUF (cstr/cohere-transcribe-2.0-GGUF, Q8_0)."
        ),
    },
    {
        "id": "mistralai/Voxtral-Mini-3B-2507",
        "label": "Voxtral Mini 3B 2507",
        "vendor": "Mistral AI",
        "family": "voxtral",
        "task": "offline-asr",
        "parameters": "~3B",
        "license": "Apache-2.0",
        "languages": ["en", "fr", "es", "de", "ru", "zh", "ja", "it", "pt", "nl"],
        "streaming": False,
        "tts": False,
        "community": False,
        "recommended": False,
        "notes": (
            "Offline ASR / audio understanding model. vLLM can serve it, but "
            "the gateway's realtime and simple-stream paths expect a streaming "
            "model; use /v1/chat/completions directly."
        ),
    },
    {
        "id": "mistralai/Voxtral-Small-24B-2507",
        "label": "Voxtral Small 24B 2507",
        "vendor": "Mistral AI",
        "family": "voxtral",
        "task": "offline-asr",
        "parameters": "~24B",
        "license": "Apache-2.0",
        "languages": ["en", "fr", "es", "de", "ru", "zh", "ja", "it", "pt", "nl"],
        "streaming": False,
        "tts": False,
        "community": False,
        "recommended": False,
        "notes": (
            "24B offline model. Roughly 48 GB in BF16, so it does not fit a "
            "24 GB GPU without quantization."
        ),
    },
    {
        "id": "mistralai/Voxtral-4B-TTS-2603",
        "label": "Voxtral 4B TTS 2603",
        "vendor": "Mistral AI",
        "family": "voxtral",
        "task": "text-to-speech",
        "parameters": "~4B",
        "license": "Apache-2.0",
        "languages": [],
        "streaming": False,
        "tts": False,
        "community": False,
        "recommended": False,
        "notes": (
            "Mistral TTS model without a vLLM-Omni recipe; use the Qwen3-TTS "
            "entries for gateway TTS instead."
        ),
    },
    {
        "id": "ghecko78/Voxtral-Mini-4B-Realtime-2602-FP8-Dynamic",
        "label": "Voxtral Mini 4B Realtime FP8 (community)",
        "vendor": "Community",
        "family": "voxtral",
        "task": "streaming-asr",
        "parameters": "~4B",
        "license": "Apache-2.0",
        "languages": [],
        "streaming": True,
        "tts": False,
        "community": True,
        "recommended": False,
        "notes": (
            "Unofficial FP8-dynamic quantization of the realtime model. It may "
            "reduce VRAM use, but only the language backbone is quantized and "
            "accuracy should be validated before relying on it."
        ),
    },
    {
        "id": "pavanperi/Voxtral-Mini-4B-Realtime-2602_W4A16_G128",
        "label": "Voxtral Mini 4B Realtime W4A16 (community)",
        "vendor": "Community",
        "family": "voxtral",
        "task": "streaming-asr",
        "parameters": "~4B",
        "license": "Apache-2.0",
        "languages": [],
        "streaming": True,
        "tts": False,
        "community": True,
        "recommended": False,
        "notes": (
            "Unofficial GPTQ 4-bit quantization of the realtime model. "
            "Validate transcription quality before using it in production."
        ),
    },
]


def catalog() -> list[dict[str, Any]]:
    """Return catalog entries with derived compatibility flags."""

    entries: list[dict[str, Any]] = []
    for entry in _CATALOG:
        item = dict(entry)
        item["gateway_compatible"] = bool(entry.get("streaming") or entry.get("tts"))
        entries.append(item)
    return entries


def catalog_ids() -> set[str]:
    return {entry["id"] for entry in _CATALOG}
