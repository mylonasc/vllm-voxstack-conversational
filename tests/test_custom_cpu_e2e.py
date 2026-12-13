"""Opt-in real CPU engines and Pipecat turn; no GPU or external LLM."""

from __future__ import annotations

import io
import json
import os
import subprocess
import wave
from pathlib import Path
from uuid import uuid4

import httpx
import pytest

from app.adapters.audio import resample_mono, wav_to_pcm16
from factory import cache
from factory.compose import write_override
from factory.controller import Selection

ROOT = Path(__file__).resolve().parents[1]
CLIP = ROOT / "spikes/006-pocket-tts/results/voices/pocket-en-cpu/en-greeting.wav"
STT = "Qwen/Qwen3-ASR-1.7B-hf"
TTS = "Ekam/Libra-TTS"
SERVICES = ("api", "agent", "qwen3-asr", "libra-tts")
AGENT_BOOT = """
import uvicorn
from apps.agent import pipeline

class LocalResponses(pipeline.OpenAIResponsesLLMService):
    def __init__(self, **kwargs):
        super().__init__(ws_url='ws://127.0.0.1:8199/v1/responses', **kwargs)

pipeline.OpenAIResponsesLLMService = LocalResponses
uvicorn.run('apps.agent.main:app', host='0.0.0.0', port=8103)
"""


@pytest.mark.docker
@pytest.mark.skipif(os.getenv("CPU_PAIR_E2E") != "1", reason="Set CPU_PAIR_E2E=1 to run real CPU engines")
def test_custom_cpu_pair_and_pipecat_turn(tmp_path: Path) -> None:
    project = f"voxstack-cpu-e2e-{uuid4().hex[:12]}"
    planned = tmp_path / "factory.yaml"
    write_override(planned, Selection(stt_id=STT, tts_id=TTS, stt_device="cpu", tts_device="cpu"))
    # The isolated test publishes only the gateway (random loopback port). It
    # uses the planned topology and points the real LLM client at a local stub.
    images = {name: f"{project}:{name}" for name in SERVICES}
    offline = json.dumps(os.getenv("VOXSTACK_E2E_OFFLINE", "0"))
    extra = tmp_path / "test.yaml"
    extra.write_text(
        "services:\n"
        f"  api:\n    image: {images['api']}\n    ports: !override ['127.0.0.1::8100']\n"
        "    environment: {SERVICE_API_KEY: '', NO_PROXY: '*', SAMPLE_RATE: '16000'}\n"
        f"  agent:\n    image: {images['agent']}\n    ports: !reset []\n"
        f"    command: {json.dumps(['python', '-c', AGENT_BOOT])}\n"
        "    environment:\n"
        "      OPENAI_API_KEY: local-test-only\n"
        "      OPENAI_MODEL: gpt-4o\n"
        "      GATEWAY_API_KEY: ''\n"
        "      NO_PROXY: '*'\n"
        "      STT_URL: ''\n      TTS_URL: ''\n      STT_MODEL: ''\n      TTS_MODEL: ''\n"
        "      STT_LANGUAGE: en\n      TTS_LANGUAGE: ''\n      TTS_VOICE: ''\n      SAMPLE_RATE: '16000'\n"
        + "".join(
            f"  {name}:\n    image: {images[name]}\n    ports: !reset []\n"
            f"    environment: {{HF_HUB_OFFLINE: {offline}, OMP_NUM_THREADS: '4', LIBRA_THREADS: '4'}}\n"
            for name in ("qwen3-asr", "libra-tts")
        ),
        encoding="utf-8",
    )
    source = cache.cache_source()
    if cache.is_named_volume(source):
        subprocess.run(["docker", "volume", "create", source], check=True, capture_output=True, timeout=20)
        with extra.open("a", encoding="utf-8") as handle:
            handle.write(f"volumes:\n  {source}:\n    external: true\n")

    env = {key: value for key, value in os.environ.items() if not key.startswith("COMPOSE_")}
    prefix = ["docker", "compose", "--env-file", "/dev/null", "-p", project, "--parallel", "1",
              "-f", str(ROOT / "deploy/compose.yaml"), "-f", str(planned), "-f", str(extra)]

    def compose(*args: str, timeout: int = 35, data: bytes | None = None) -> bytes:
        result = subprocess.run(prefix + list(args), cwd=ROOT, env=env, input=data,
                                capture_output=True, timeout=timeout)
        assert result.returncode == 0, result.stderr.decode(errors="replace")
        return result.stdout

    try:
        config = json.loads(compose("config", "--format", "json"))["services"]
        assert not {"vllm", "vllm-tts"}.intersection(config)
        for name in SERVICES:
            service = config[name]
            assert not service.get("gpus")
            assert not service.get("deploy", {}).get("resources", {}).get("reservations", {}).get("devices")
        compose("up", "--build", "--wait", "--wait-timeout", "300", "agent", timeout=1200)
        assert set(compose("ps", "-a", "--services").decode().split()) == set(SERVICES)
        address = compose("port", "api", "8100").decode().strip()
        fixture = CLIP.read_bytes()
        with httpx.Client(base_url=f"http://{address}", timeout=120, trust_env=False) as client:
            assert client.get("/ready").raise_for_status().json()["status"] == "ready"
            engines = client.get("/engines").raise_for_status().json()["data"]
            assert {(row["id"], row["status"], row["model"]) for row in engines} == {
                ("qwen3-asr", "ready", STT), ("libra-tts", "ready", TTS),
            }
            text = client.post("/v1/audio/transcriptions", files={"file": ("probe.wav", fixture, "audio/wav")},
                               data={"engine": "qwen3-asr", "model": STT, "language": "en"})
            assert text.raise_for_status().json()["text"].strip()
            audio = client.post("/v1/audio/speech", json={"engine": "libra-tts", "model": TTS,
                                                         "input": "Your table is ready."})
            with wave.open(io.BytesIO(audio.raise_for_status().content)) as wav:
                assert wav.getnframes() > 0 and wav.getframerate() > 0
                assert any(wav.readframes(wav.getnframes()))

        pcm, rate, channels = wav_to_pcm16(fixture)
        assert channels == 1, "Expected a mono WebSocket test fixture"
        probe = (Path(__file__).parent / "fixtures" / "pipecat_cpu_turn.py").read_text(encoding="utf-8")
        output = compose("exec", "-T", "agent", "python", "-c", probe, timeout=180,
                         data=resample_mono(pcm, rate, 16_000))
        assert b"Pipecat turn passed" in output, output.decode(errors="replace")
    except (AssertionError, subprocess.TimeoutExpired, httpx.HTTPError):
        print(compose("logs", "--no-color", "--tail", "35").decode(errors="replace"))
        raise
    finally:
        subprocess.run(prefix + ["down", "--volumes"], cwd=ROOT, env=env, check=True, timeout=90)
        subprocess.run(["docker", "image", "rm", *images.values()], capture_output=True, timeout=30)
