"""Static model catalog (S01).

Lists resident and custom speech models, with capabilities read from
engines/*/capability.json. Ports come from engines/ports.py (single source of truth);
gateway mirror app/config.py:ENGINE_PORT_DEFAULTS is asserted in tests.

Read-only in S01: list_models() / get_model(). No selection logic yet.
"""

from __future__ import annotations

import json
from pathlib import Path

from .spec import ModelSpec, ServingSpec

_REPO_ROOT = Path(__file__).resolve().parent.parent


def _ports() -> dict[str, dict[str, int | None]]:
    try:
        from engines.ports import PORTS  # type: ignore[import]

        return PORTS
    except Exception:
        return {}


def _capability(family: str) -> dict:
    """Load engines/<family>/capability.json best-effort ({} when absent)."""
    for cand in (
        _REPO_ROOT / "engines" / family / "capability.json",
        Path("engines") / family / "capability.json",
    ):
        try:
            if cand.exists():
                return json.loads(cand.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
    return {}


def _svc(
    family: str,
    image: str,
    port_key: str,
    gpu_class: str = "cpu",  # type: ignore[assignment]
    concurrency: str = "shared-server",
    env_defaults: dict[str, str] | None = None,
) -> ServingSpec:
    ports = _ports()
    entry = ports.get(port_key, ports.get(family, {}))
    return ServingSpec(
        family=family,
        image=image,
        host_port=entry.get("host"),
        container_port=entry.get("container"),
        gpu_class=gpu_class,  # type: ignore[arg-type]
        concurrency=concurrency,
        env_defaults=dict(env_defaults or {}),
    )


_VLLM_IMAGE = "voxstack-vllm:local"

# Qwen3-TTS CustomVoice demo voices (agent default catalog).
_QWEN_TTS_VOICES = ("ryan", "vivian", "aiden", "serena", "dylan", "eric", "sohee")
_LIBRA_VOICES = ("aliya", "bob", "jon", "maya", "nina", "omar", "sam", "sofia")
_POCKET_VOICES = ("alba", "anna", "estelle", "giovanni", "lola", "juergen", "rafael")


def _qwen_tts_capability(size: str) -> dict:
    # Keep the factory stdlib-only: mirror the gateway adapter's public record.
    model = f"Qwen/Qwen3-TTS-12Hz-{size}-CustomVoice"
    return {
        "id": f"qwen3-tts/qwen3-tts-{size.lower()}-customvoice",
        "tasks": ["synthesize"],
        "input_streaming": "complete",
        "output_streaming": "generation-streaming",
        "partials": "native",
        "turn_ownership": "external",
        "voices": list(_QWEN_TTS_VOICES),
        "voice_ref_kinds": ["name"],
        "concurrency": "shared-server",
        "transports": ["http"],
        "license": "apache-2.0",
        "extras": [],
        "provenance": {"model": model},
    }


def _catalog() -> list[ModelSpec]:
    return [
        ModelSpec(
            id="mistralai/Voxtral-Mini-4B-Realtime-2602",
            role="stt",
            runtime="vllm",
            family="voxtral",
            params="~4B",
            size_gb=8.0,
            license="Apache-2.0",
            languages=("en", "fr", "es", "de", "ru", "zh", "ja", "it", "pt", "nl", "ar", "hi", "ko"),
            streaming=True,
            gateway_compatible=True,
            recommended=True,
            notes="Default realtime model. Natively streaming with sub-500 ms delay.",
            capabilities=_capability("voxtral"),
            capability_id="voxtral/voxtral-realtime",
            serving=_svc("voxtral", _VLLM_IMAGE, "vllm-stt", "resident", "shared-server"),
        ),
        ModelSpec(
            id="mistralai/Voxtral-Mini-4B-Realtime-Arabic",
            role="stt",
            runtime="vllm",
            family="voxtral",
            params="~4.4B",
            size_gb=8.5,
            license="Apache-2.0",
            languages=("ar",),
            streaming=True,
            gateway_compatible=True,
            notes="Arabic-focused fine-tune, drop-in replacement for Arabic audio.",
            capabilities=_capability("voxtral"),
            capability_id="voxtral/voxtral-realtime-arabic",
            serving=_svc("voxtral", _VLLM_IMAGE, "vllm-stt", "resident", "shared-server"),
        ),
        ModelSpec(
            id="CohereLabs/cohere-transcribe-2.0-vllm",
            role="stt",
            runtime="custom-harness",
            family="cohere-transcribe",
            params="~2B",
            size_gb=4.0,
            license="Cohere gated weights (accept terms + HF_TOKEN)",
            languages=("en", "fr", "es", "de", "pt", "el", "nl", "pl", "it", "ar", "zh", "ja", "ko", "vi"),
            streaming=False,
            gateway_compatible=True,
            notes="Open-weight batch ASR with word timestamps. Needs dedicated vLLM image, swap-in (not alongside base pair).",
            capabilities=_capability("cohere-transcribe"),
            capability_id="cohere/cohere-transcribe-2.0",
            serving=_svc(
                "cohere-transcribe",
                "vllm/vllm-openai:cohere-asr-v2",
                "cohere-transcribe",
                "exclusive-gpu",
                "shared-server",
            ),
        ),
        ModelSpec(
            id="ibm-granite/granite-speech-5.0-470m-turboctc",
            role="stt",
            runtime="custom-harness",
            family="granite-turboctc",
            params="~0.47B",
            size_gb=1.9,
            license="Apache-2.0",
            languages=("de", "en", "es", "fr", "it", "nl", "pt"),
            streaming=False,
            gateway_compatible=True,
            notes="CTC batch ASR; word timestamps via audio.cpp only (undeclared). GPU or CPU.",
            capabilities=_capability("granite-turboctc"),
            capability_id="granite/granite-speech-5.0-470m-turboctc",
            serving=_svc(
                "granite-turboctc",
                "engines/granite-turboctc",
                "granite-turboctc",
                "cpu",
                "shared-server",
                {"GRANITE_DEVICE": "cuda", "GRANITE_DTYPE": "float16"},
            ),
        ),
        ModelSpec(
            id="Qwen/Qwen3-ASR-1.7B-hf",
            role="stt",
            runtime="custom-harness",
            family="qwen3-asr",
            params="~1.7B",
            size_gb=3.5,
            license="Apache-2.0",
            languages=(),
            streaming=False,
            gateway_compatible=True,
            notes="Batch ASR; streaming mode unmeasured, undeclared. GPU or CPU.",
            capabilities=_capability("qwen3-asr"),
            capability_id="qwen3-asr/qwen3-asr-1.7b",
            serving=_svc(
                "qwen3-asr", "engines/qwen3-asr", "qwen3-asr", "cpu", "shared-server",
                {"QWEN_ASR_DEVICE": "cuda", "QWEN_ASR_DTYPE": "bfloat16"},
            ),
        ),
        ModelSpec(
            id="Qwen/Qwen3-ASR-0.6B-hf",
            role="stt",
            runtime="custom-harness",
            family="qwen3-asr",
            params="~0.6B",
            size_gb=1.2,
            license="Apache-2.0",
            languages=(),
            streaming=False,
            gateway_compatible=True,
            notes="Smaller Qwen3-TTS sibling ASR; same harness image, lower VRAM.",
            capabilities=_capability("qwen3-asr"),
            capability_id="qwen3-asr/qwen3-asr-0.6b",
            serving=_svc(
                "qwen3-asr", "engines/qwen3-asr", "qwen3-asr", "cpu", "shared-server",
                {"QWEN_ASR_DEVICE": "cuda", "QWEN_ASR_DTYPE": "bfloat16"},
            ),
        ),
        ModelSpec(
            id="nvidia/nemotron-speech-streaming-en-0.6b",
            role="stt",
            runtime="custom-harness",
            family="nemotron-streaming",
            params="~0.6B",
            size_gb=1.2,
            license="nvidia-open-model",
            languages=("en",),
            streaming=False,
            gateway_compatible=True,
            notes="Streaming-capable weights served batch today (chunk_ms in {80,160,560,1120}). Single-lane.",
            capabilities=_capability("nemotron-streaming"),
            capability_id="nemotron/nemotron-speech-streaming-en-0.6b",
            serving=_svc(
                "nemotron-streaming",
                "engines/nemotron-streaming",
                "nemotron-streaming",
                "exclusive-gpu",
                "single-lane",
                {"NEMOTRON_DEVICE": "cuda"},
            ),
        ),
        ModelSpec(
            id="kyutai/stt-1b-en_fr-trfs",
            role="stt",
            runtime="custom-harness",
            family="kyutai-stt",
            params="~1B",
            size_gb=2.0,
            license="CC-BY-4.0",
            languages=("en", "fr"),
            streaming=False,
            gateway_compatible=True,
            notes="Delayed-streams native STT (Mimi + Moshi-style decoder), 0.5s delay, semantic VAD. Batch today; realtime undeclared. GPU or CPU (first-class).",
            capabilities=_capability("kyutai-stt"),
            capability_id="kyutai/stt-1b-en_fr-trfs",
            serving=_svc(
                "kyutai-stt",
                "engines/kyutai-stt",
                "kyutai-stt",
                "cpu",
                "single-lane",
                {"KYUTAI_MODEL_ID": "kyutai/stt-1b-en_fr-trfs", "KYUTAI_DEVICE": "cuda", "KYUTAI_DTYPE": "bfloat16"},
            ),
        ),
        ModelSpec(
            id="kyutai/stt-2.6b-en-trfs",
            role="stt",
            runtime="custom-harness",
            family="kyutai-stt",
            params="~2.6B",
            size_gb=5.2,
            license="CC-BY-4.0",
            languages=("en",),
            streaming=False,
            gateway_compatible=True,
            notes="EN-only accuracy anchor (2.5s delay). Batch only; same harness image as the 1B realtime pick.",
            capabilities=_capability("kyutai-stt"),
            capability_id="kyutai/stt-2.6b-en",
            serving=_svc(
                "kyutai-stt",
                "engines/kyutai-stt",
                "kyutai-stt",
                "cpu",
                "single-lane",
                {"KYUTAI_MODEL_ID": "kyutai/stt-2.6b-en-trfs", "KYUTAI_DEVICE": "cuda", "KYUTAI_DTYPE": "bfloat16"},
            ),
        ),
        ModelSpec(
            id="Systran/faster-whisper-base",
            role="stt",
            runtime="custom-harness",
            family="faster-whisper",
            params="~0.07B",
            size_gb=0.15,
            license="MIT (code); Whisper weights under their own terms",
            languages=(),
            streaming=False,
            gateway_compatible=True,
            notes="CTranslate2 Whisper baseline, CPU-friendly (int8). Concurrency unverified under load.",
            capabilities=_capability("faster-whisper"),
            capability_id="whisper/base",
            serving=_svc(
                "faster-whisper",
                "engines/faster-whisper",
                "faster-whisper",
                "cpu",
                "shared-server",
                {"WHISPER_MODEL_SIZE": "base", "WHISPER_DEVICE": "cpu", "WHISPER_COMPUTE_TYPE": "int8"},
            ),
        ),
        ModelSpec(
            id="mistralai/Voxtral-Mini-3B-2507",
            role="stt",
            runtime="vllm",
            family="voxtral",
            params="~3B",
            size_gb=6.0,
            license="Apache-2.0",
            languages=("en", "fr", "es", "de", "ru", "zh", "ja", "it", "pt", "nl"),
            streaming=False,
            gateway_compatible=False,
            notes="Offline ASR / audio understanding. Servable by vLLM but no gateway realtime path; use /v1/chat/completions.",
            capabilities={},
            capability_id="voxtral/voxtral-mini-3b-2507",
            serving=_svc("voxtral", _VLLM_IMAGE, "vllm-stt", "resident", "shared-server"),
        ),
        ModelSpec(
            id="mistralai/Voxtral-Small-24B-2507",
            role="stt",
            runtime="vllm",
            family="voxtral",
            params="~24B",
            size_gb=48.0,
            license="Apache-2.0",
            languages=("en", "fr", "es", "de", "ru", "zh", "ja", "it", "pt", "nl"),
            streaming=False,
            gateway_compatible=False,
            notes="24B offline model. ~48 GB BF16, does not fit 24 GB GPU without quantization.",
            capabilities={},
            capability_id="voxtral/voxtral-small-24b-2507",
            serving=_svc("voxtral", _VLLM_IMAGE, "vllm-stt", "resident", "shared-server"),
        ),
        ModelSpec(
            id="ghecko78/Voxtral-Mini-4B-Realtime-2602-FP8-Dynamic",
            role="stt",
            runtime="vllm",
            family="voxtral",
            params="~4B",
            size_gb=4.5,
            license="Apache-2.0",
            languages=(),
            streaming=True,
            gateway_compatible=True,
            notes="Unofficial FP8-dynamic quant. Validate quality before relying on it.",
            capabilities={},
            capability_id="voxtral/voxtral-realtime-fp8",
            serving=_svc("voxtral", _VLLM_IMAGE, "vllm-stt", "resident", "shared-server"),
        ),
        ModelSpec(
            id="pavanperi/Voxtral-Mini-4B-Realtime-2602_W4A16_G128",
            role="stt",
            runtime="vllm",
            family="voxtral",
            params="~4B",
            size_gb=3.0,
            license="Apache-2.0",
            languages=(),
            streaming=True,
            gateway_compatible=True,
            notes="Unofficial GPTQ 4-bit quant. Validate transcription quality.",
            capabilities={},
            capability_id="voxtral/voxtral-realtime-w4a16",
            serving=_svc("voxtral", _VLLM_IMAGE, "vllm-stt", "resident", "shared-server"),
        ),
        ModelSpec(
            id="Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
            role="tts",
            runtime="vllm-omni",
            family="qwen3-tts",
            params="~1.7B",
            size_gb=3.5,
            license="Apache-2.0",
            languages=("en", "zh"),
            voices=_QWEN_TTS_VOICES,
            streaming=True,
            gateway_compatible=True,
            recommended=True,
            notes="Predefined-voice TTS through vLLM-Omni. POST /v1/audio/speech with voice name.",
            capabilities=_qwen_tts_capability("1.7B"),
            capability_id="qwen3-tts/qwen3-tts-1.7b-customvoice",
            serving=_svc("qwen3-tts", _VLLM_IMAGE, "vllm-tts", "resident", "shared-server"),
        ),
        ModelSpec(
            id="Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
            role="tts",
            runtime="vllm-omni",
            family="qwen3-tts",
            params="~0.6B",
            size_gb=1.2,
            license="Apache-2.0",
            languages=("en", "zh"),
            voices=_QWEN_TTS_VOICES,
            streaming=True,
            gateway_compatible=True,
            notes="Smaller CustomVoice TTS, lower VRAM, faster synthesis.",
            capabilities=_qwen_tts_capability("0.6B"),
            capability_id="qwen3-tts/qwen3-tts-0.6b-customvoice",
            serving=_svc("qwen3-tts", _VLLM_IMAGE, "vllm-tts", "resident", "shared-server"),
        ),
        ModelSpec(
            id="Ekam/Libra-TTS",
            role="tts",
            runtime="custom-harness",
            family="libra-tts",
            params="unknown",
            size_gb=None,
            license="Apache-2.0",
            languages=(),
            voices=_LIBRA_VOICES,
            streaming=True,
            gateway_compatible=True,
            notes="8 voices + styles via extras style. SSE is delivery chunking, not native streaming. Single-lane.",
            capabilities=_capability("libra-tts"),
            capability_id="libra/libra-tts",
            serving=_svc(
                "libra-tts", "engines/libra-tts", "libra-tts", "cpu", "single-lane",
                {"LIBRA_BACKEND": "cuda", "LIBRA_THREADS": "16"},
            ),
        ),
        ModelSpec(
            id="kyutai/pocket-tts",
            role="tts",
            runtime="custom-harness",
            family="pocket-tts",
            params="unknown",
            size_gb=None,
            license="CC-BY-4.0, gated weights (accept terms + HF_TOKEN)",
            languages=(),
            voices=_POCKET_VOICES,
            streaming=True,
            gateway_compatible=True,
            notes="True streaming, cloning-capable (voice_ref_kinds audio/clone/name). CPU-first, single-lane lock+queue.",
            capabilities=_capability("pocket-tts"),
            capability_id="pocket/pocket-tts",
            serving=_svc(
                "pocket-tts", "engines/pocket-tts", "pocket-tts", "cpu", "single-lane",
                {"POCKET_DEVICE": "cpu"},
            ),
        ),
        ModelSpec(
            id="mistralai/Voxtral-4B-TTS-2603",
            role="tts",
            runtime="vllm",
            family="voxtral",
            params="~4B",
            size_gb=8.0,
            license="Apache-2.0",
            languages=(),
            voices=(),
            streaming=False,
            gateway_compatible=False,
            notes="Mistral TTS without vLLM-Omni recipe; use Qwen3-TTS entries for gateway TTS.",
            capabilities={},
            capability_id="voxtral/voxtral-4b-tts-2603",
            serving=_svc("voxtral", _VLLM_IMAGE, "vllm-tts", "resident", "shared-server"),
        ),
    ]


_CATALOG: list[ModelSpec] = _catalog()
_BY_ID: dict[str, ModelSpec] = {m.id: m for m in _CATALOG}


def list_models(role: str | None = None) -> list[ModelSpec]:
    """Return catalog entries, optionally filtered by role (stt|tts|llm)."""
    if role is None:
        return list(_CATALOG)
    want = role.strip().lower()
    return [m for m in _CATALOG if m.role == want]


def get_model(model_id: str) -> ModelSpec | None:
    """Return one entry by canonical id, or None."""
    return _BY_ID.get(model_id)
