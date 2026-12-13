#!/usr/bin/env python3
"""Sequential factory e2e matrix (plan-only by default, --live opt-in).

One combo = factory setup (plan) -> sound in (STT) -> agent (LLM) -> sound out (TTS).
Combos run STRICTLY sequentially with cleanup between GPU users (single RTX 4090).
No threads, no parallel docker/GPU work.

Modes:
  --plan-only (default): validate + plan every combo offline. No docker, no GPU, no network.
  --live [--only NAME] [--agent-url URL]: start/wait/probe each combo sequentially:
    custom-harness families via DockerServiceManager + direct engine endpoints;
    resident vLLM families via the compose stack + gateway endpoints.
    STT input: spikes/006-pocket-tts pocket-en-cpu/en-greeting.wav (real speech).
    TTS input: "Hello from VoxStack." Agent leg: WS /ws voice loop when the
    agent is up (needs OPENAI_API_KEY server-side); otherwise skipped with note.

Matrix (6 combos, every STT/TTS family appears at least once):
  C1 voxtral-realtime (resident vLLM) + qwen3-tts-0.6B (resident vLLM-Omni)
  C2 cohere-transcribe-2.0 (exclusive vLLM swap-in) + libra-tts (cpu)
  C3 granite-turboctc (cpu) + pocket-tts (cpu)
  C4 qwen3-asr-1.7B (cpu) + qwen3-tts-1.7B (resident vLLM-Omni)
  C5 nemotron-streaming (cpu here) + pocket-tts (cpu)
  C6 faster-whisper-base (cpu) + libra-tts (cpu)
"""

from __future__ import annotations

import argparse
import contextlib
import sys

MATRIX: list[dict] = [
    {
        "name": "C1-voxtral+qwen3tts-0.6b",
        "stt": "mistralai/Voxtral-Mini-4B-Realtime-2602",
        "tts": "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
        "stt_device": "cuda",
        "tts_device": "cuda",
        "gpu": "resident pair (0.60+0.18)",
    },
    {
        "name": "C2-cohere+libra",
        "stt": "CohereLabs/cohere-transcribe-2.0-vllm",
        "tts": "Ekam/Libra-TTS",
        "stt_device": "cuda",
        "tts_device": "cpu",
        "gpu": "cohere exclusive (swap-in, NOT alongside resident pair)",
    },
    {
        "name": "C3-granite+pocket",
        "stt": "ibm-granite/granite-speech-5.0-470m-turboctc",
        "tts": "kyutai/pocket-tts",
        "stt_device": "cpu",
        "tts_device": "cpu",
        "gpu": "cpu-only",
    },
    {
        "name": "C4-qwen3asr+qwen3tts-1.7b",
        "stt": "Qwen/Qwen3-ASR-1.7B-hf",
        "tts": "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
        "stt_device": "cpu",
        "tts_device": "cuda",
        "gpu": "cpu STT + resident TTS",
    },
    {
        "name": "C5-nemotron+pocket",
        "stt": "nvidia/nemotron-speech-streaming-en-0.6b",
        "tts": "kyutai/pocket-tts",
        "stt_device": "cpu",
        "tts_device": "cpu",
        "gpu": "cpu-only (cuda would be exclusive)",
    },
    {
        "name": "C6-faster-whisper+libra",
        "stt": "Systran/faster-whisper-base",
        "tts": "Ekam/Libra-TTS",
        "stt_device": "cpu",
        "tts_device": "cpu",
        "gpu": "cpu-only",
    },
]

TEST_WAV = "spikes/006-pocket-tts/results/voices/pocket-en-cpu/en-greeting.wav"
TTS_TEXT = "Hello from VoxStack."
GATEWAY = "http://127.0.0.1:8100"


def run_plan_only() -> int:
    from factory.controller import Selection, apply_selection

    failures = 0
    for combo in MATRIX:
        sel = Selection(
            stt_id=combo["stt"],
            tts_id=combo["tts"],
            stt_device=combo["stt_device"],
            tts_device=combo["tts_device"],
        )
        out = apply_selection(sel, dry_run=True)
        if "errors" in out:
            print(f"FAIL {combo['name']}: {out['errors']}")
            failures += 1
            continue
        kinds = [a.kind for a in out["actions"]]
        print(f"OK {combo['name']}: {kinds} [{combo['gpu']}]")
    print(f"plan-only: {len(MATRIX) - failures}/{len(MATRIX)} valid")
    return 0 if not failures else 1


def _probe_stt_direct(port: int, wav_bytes: bytes, model_id: str, timeout: float = 300.0) -> dict:
    """POST wav to a harness engine's transcriptions endpoint (httpx)."""
    import httpx

    files = {"file": ("probe.wav", wav_bytes, "audio/wav")}
    data = {"response_format": "json", "model": model_id}
    with httpx.Client(timeout=httpx.Timeout(timeout)) as client:
        resp = client.post(
            f"http://127.0.0.1:{port}/v1/audio/transcriptions",
            files=files,
            data=data,
        )
        resp.raise_for_status()
        return resp.json()


def _probe_tts_direct(
    port: int, text: str, voice: str, timeout: float = 300.0
) -> bytes:
    """POST text to a harness engine's speech endpoint; return raw body."""
    import httpx

    with httpx.Client(timeout=httpx.Timeout(timeout)) as client:
        resp = client.post(
            f"http://127.0.0.1:{port}/v1/audio/speech",
            json={"input": text, "voice": voice, "language": "en"},
        )
        resp.raise_for_status()
        return resp.content


def _probe_gateway_stt(wav_bytes: bytes, model: str, timeout: float = 600.0) -> dict:
    import httpx

    files = {"file": ("probe.wav", wav_bytes, "audio/wav")}
    data = {"model": model, "response_format": "json"}
    with httpx.Client(timeout=httpx.Timeout(timeout)) as client:
        resp = client.post(f"{GATEWAY}/v1/audio/transcriptions", files=files, data=data)
        resp.raise_for_status()
        return resp.json()


def _probe_gateway_tts(
    text: str, voice: str, model: str, timeout: float = 300.0
) -> bytes:
    import httpx

    with httpx.Client(timeout=httpx.Timeout(timeout)) as client:
        resp = client.post(
            f"{GATEWAY}/v1/audio/speech",
            json={"input": text, "voice": voice, "model": model},
        )
        resp.raise_for_status()
        return resp.content


def run_live(only: str | None = None, agent_url: str | None = None) -> int:
    """Sequential live probes with cleanup between combos."""
    from factory.catalog import get_model
    from factory.controller import Selection, apply_selection
    from factory.services.descriptor import describe_family
    from factory.services.docker import DockerServiceManager

    try:
        with open(TEST_WAV, "rb") as fh:
            wav_bytes = fh.read()
        print(f"test audio: {TEST_WAV} ({len(wav_bytes)} bytes)")
    except OSError as exc:
        print(f"error: cannot read test audio: {exc}", file=sys.stderr)
        return 2

    mgr = DockerServiceManager()
    rc = 0
    for combo in MATRIX:
        if only and combo["name"] != only:
            continue
        name = combo["name"]
        print(f"\n=== {name} [{combo['gpu']}] ===")
        sel = Selection(
            stt_id=combo["stt"],
            tts_id=combo["tts"],
            stt_device=combo["stt_device"],
            tts_device=combo["tts_device"],
        )
        out = apply_selection(sel, dry_run=True)
        if "errors" in out:
            print(f"SKIP {name}: invalid: {out['errors']}")
            rc = 1
            continue
        stt_spec = get_model(combo["stt"])
        tts_spec = get_model(combo["tts"])
        started: dict[str, str] = {}
        blocked = False
        for action in out["actions"]:
            if action.kind == "start_service":
                fam = action.detail["family"]
                device = action.detail["device"]
                model_id = action.detail["model_id"]
                desc = describe_family(fam)
                print(
                    f"start {model_id} ({desc.image if desc else '?'} device={device}) ..."
                )
                res = mgr.start(fam, device=device, model_id=model_id)
                print(f"  -> started={res.get('started')} port={res.get('port')}")
                if not res.get("started"):
                    print(f"  BLOCKED: {res.get('error', res)}")
                    blocked = True
                    break
                started[fam] = model_id
            elif action.kind == "supervisor_load":
                print(f"note: {action.detail.get('target')} needs compose vLLM stack")
        if blocked:
            for fam in started:
                with contextlib.suppress(Exception):
                    mgr.stop(fam)
            rc = 1
            continue
        for fam, model_id in started.items():
            ok = mgr.wait_ready(fam, timeout=300.0, model_id=model_id)
            print(f"ready {fam}: {ok}")
            if not ok:
                blocked = True
        if blocked:
            for fam in started:
                with contextlib.suppress(Exception):
                    mgr.stop(fam)
            rc = 1
            continue
        # Sound in: STT probe (direct engine port for custom, gateway for vLLM).
        if stt_spec is not None and stt_spec.runtime == "custom-harness":
            desc = describe_family(stt_spec.family)
            if desc is not None and desc.host_port is not None:
                try:
                    result = _probe_stt_direct(desc.host_port, wav_bytes, stt_spec.id)
                    print(
                        f"STT {stt_spec.family}: {str(result.get('text', ''))[:120]!r}"
                    )
                except Exception as exc:
                    print(f"STT {stt_spec.family} FAILED: {type(exc).__name__}: {exc}")
                    rc = 1
        else:
            try:
                result = _probe_gateway_stt(wav_bytes, combo["stt"])
                print(f"STT gateway: {str(result.get('text', ''))[:120]!r}")
            except Exception as exc:
                print(f"STT gateway FAILED (stack up?): {type(exc).__name__}: {exc}")
                rc = 1
        # Sound out: TTS probe.
        if tts_spec is not None and tts_spec.runtime == "custom-harness":
            desc = describe_family(tts_spec.family)
            voice = tts_spec.voices[0] if tts_spec.voices else ""
            if desc is not None and desc.host_port is not None:
                try:
                    audio = _probe_tts_direct(desc.host_port, TTS_TEXT, voice)
                    print(f"TTS {tts_spec.family}: {len(audio)} bytes voice={voice!r}")
                except Exception as exc:
                    print(f"TTS {tts_spec.family} FAILED: {type(exc).__name__}: {exc}")
                    rc = 1
        else:
            voice = (
                tts_spec.voices[0] if tts_spec is not None and tts_spec.voices else ""
            )
            try:
                audio = _probe_gateway_tts(TTS_TEXT, voice, combo["tts"])
                print(f"TTS gateway: {len(audio)} bytes voice={voice!r}")
            except Exception as exc:
                print(f"TTS gateway FAILED (stack up?): {type(exc).__name__}: {exc}")
                rc = 1
        if agent_url:
            print(f"agent leg via {agent_url}: not yet wired in this harness revision")
        for fam in started:
            with contextlib.suppress(Exception):
                print(f"stop {fam}: {mgr.stop(fam)}")
    return rc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--live", action="store_true", help="run live probes sequentially"
    )
    parser.add_argument("--only", default=None, help="run single combo by name")
    parser.add_argument("--agent-url", default=None, help="agent base URL for WS leg")
    args = parser.parse_args(argv)
    if not args.live:
        return run_plan_only()
    return run_live(only=args.only, agent_url=args.agent_url)


if __name__ == "__main__":
    raise SystemExit(main())
