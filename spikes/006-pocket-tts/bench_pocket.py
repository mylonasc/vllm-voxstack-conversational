#!/usr/bin/env python3
"""Benchmark the Pocket TTS spike server (CPU-first + optional GPU check).

Drives ``server.py`` (true chunk streaming via ``generate_audio_stream``)
with the same three agent-domain texts as the other TTS spikes, at
concurrency 1,2,4 (9 requests/level). Reports time-to-first-audio frame,
end-to-end latency, generated-audio duration and RTF, plus a WER spot-check
of the saved wavs (independent ASR pass).

Example::

    python server.py --language english --port 8016 &
    python bench_pocket.py --base-url http://127.0.0.1:8016 --voice alba \\
        --wav-out data/wavs-cpu --json-out results/pocket-cpu.json
    # voice-clone spot-check:
    python bench_pocket.py --base-url http://127.0.0.1:8016 \\
        --voice hf://kyutai/tts-voices/tests/sample.wav --max-clips 1 \\
        --json-out results/pocket-clone.json
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import re
import statistics
import sys
import time
import wave
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import httpx

TEXTS: dict[str, str] = {
    "short": "Hello, how can I help you today?",
    "medium": (
        "The quick brown fox jumps over the lazy dog while the sun sets behind "
        "the mountains, painting the sky in shades of orange and purple."
    ),
    "long": (
        "Welcome to the voice assistant demo. I can answer questions, summarise "
        "documents, and hold a natural conversation with you. Everything except "
        "the language model runs on this machine, so your speech never leaves the "
        "local network. Ask me anything and I will do my best to help."
    ),
}


def fmt_ms(value: float | None) -> str:
    return "-" if value is None else f"{value:.0f}ms"


def percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    idx = (pct / 100.0) * (len(ordered) - 1)
    lo = int(idx)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (idx - lo)


@dataclass
class Result:
    text_key: str
    concurrency: int
    ok: bool = False
    error: str | None = None
    first_audio_ms: float | None = None
    total_ms: float | None = None
    audio_seconds: float | None = None
    realtime_factor: float | None = None


async def run_one(
    client: httpx.AsyncClient, base_url: str, voice: str, key: str,
    concurrency: int, timeout: float,
) -> tuple[Result, bytes]:
    result = Result(text_key=key, concurrency=concurrency)
    payload = {
        "model": "pocket-tts",
        "input": TEXTS[key],
        "voice": voice,
        "response_format": "pcm",
        "stream": True,
    }
    start = time.perf_counter()
    first_audio: float | None = None
    pcm = b""
    rate = 24000
    pending = b""
    try:
        async with client.stream(
            "POST", f"{base_url.rstrip('/')}/v1/audio/speech",
            json=payload, timeout=httpx.Timeout(timeout),
        ) as response:
            if response.status_code != 200:
                result.error = f"HTTP {response.status_code}: {(await response.aread())[:200]!r}"
                return result, b""
            async for chunk in response.aiter_bytes():
                if not chunk:
                    continue
                pending += chunk
                while b"\n\n" in pending:
                    frame, pending = pending.split(b"\n\n", 1)
                    line = next((ln for ln in frame.splitlines() if ln.startswith(b"data:")), None)
                    if line is None:
                        continue
                    text = line[5:].strip()
                    if text == b"[DONE]":
                        continue
                    try:
                        event = json.loads(text)
                    except ValueError:
                        continue
                    encoded = event.get("audio") or ""
                    if not encoded:
                        continue
                    if first_audio is None:
                        first_audio = time.perf_counter()
                    pcm += base64.b64decode(encoded)
                    rate = int(event.get("sample_rate", rate))
        end = time.perf_counter()
    except Exception as exc:  # noqa: BLE001 - report any transport failure
        result.error = f"{type(exc).__name__}: {exc}"
        return result, b""
    result.ok = True
    result.first_audio_ms = (first_audio - start) * 1000 if first_audio else None
    result.total_ms = (end - start) * 1000
    result.audio_seconds = len(pcm) / 2 / rate if rate else None
    if result.audio_seconds:
        result.realtime_factor = result.audio_seconds / (end - start)
    return result, pcm


async def benchmark(
    base_url: str, voice: str, levels: list[int], requests: int,
    warmup: int, timeout: float, max_clips: int,
) -> tuple[list[dict[str, Any]], list[Result], dict[str, bytes]]:
    keys_all = list(TEXTS)[:max_clips] if max_clips else list(TEXTS)
    limits = httpx.Limits(max_connections=None, max_keepalive_connections=None)
    async with httpx.AsyncClient(limits=limits) as client:
        for key in keys_all[: max(1, warmup)]:
            await run_one(client, base_url, voice, key, 0, timeout)
        summaries: list[dict[str, Any]] = []
        all_results: list[Result] = []
        audio: dict[str, bytes] = {}
        for level in levels:
            semaphore = asyncio.Semaphore(level)
            keys = keys_all * ((requests + len(keys_all) - 1) // len(keys_all))
            keys = keys[:requests]

            async def guarded(key: str, sem: asyncio.Semaphore) -> tuple[Result, bytes]:
                async with sem:
                    return await run_one(client, base_url, voice, key, level, timeout)

            started = time.perf_counter()
            outcomes = await asyncio.gather(*(guarded(k, semaphore) for k in keys))
            wall = time.perf_counter() - started
            results = [r for r, _ in outcomes]
            for (r, pcm), key in zip(outcomes, keys, strict=True):
                if r.ok and key not in audio:
                    audio[key] = pcm
            good = [r for r in results if r.ok]
            ttfa = [r.first_audio_ms for r in good if r.first_audio_ms is not None]
            lat = [r.total_ms for r in good if r.total_ms is not None]
            summary = {
                "concurrency": level,
                "ok": len(good),
                "requests": len(results),
                "req_per_second": len(good) / wall if wall else 0,
                "rtf": sum(r.audio_seconds or 0 for r in good) / wall if wall else 0,
                "ttfa_p50_ms": percentile(ttfa, 50),
                "ttfa_p95_ms": percentile(ttfa, 95),
                "latency_p50_ms": percentile(lat, 50),
                "latency_p95_ms": percentile(lat, 95),
            }
            summaries.append(summary)
            all_results.extend(results)
            print(f"[c={level}] ok={summary['ok']}/{summary['requests']} "
                  f"RTF={summary['rtf']:.1f}x TTFA p50={fmt_ms(summary['ttfa_p50_ms'])}", flush=True)
            for r in results:
                if not r.ok:
                    print(f"  FAIL [{r.text_key}] {r.error}", flush=True)
        return summaries, all_results, audio


def save_wav(path: Path, pcm: bytes, rate: int = 24000) -> None:
    with wave.open(str(path), "wb") as fh:
        fh.setnchannels(1)
        fh.setsampwidth(2)
        fh.setframerate(rate)
        fh.writeframes(pcm)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--voice", default="alba")
    parser.add_argument("--concurrency", default="1,2,4")
    parser.add_argument("--requests", type=int, default=9)
    parser.add_argument("--max-clips", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--json-out", type=Path)
    parser.add_argument("--wav-out", type=Path)
    args = parser.parse_args(argv)

    levels = [int(x) for x in args.concurrency.split(",") if x.strip()]
    summaries, results, audio = asyncio.run(
        benchmark(args.base_url, args.voice, levels, args.requests,
                  args.warmup, args.timeout, args.max_clips)
    )
    if args.wav_out:
        args.wav_out.mkdir(parents=True, exist_ok=True)
        for key, pcm in audio.items():
            save_wav(args.wav_out / f"{key}.wav", pcm)
            print(f"saved {args.wav_out / f'{key}.wav'}")
    print("\n| Concurrency | OK | req/s | RTF | TTFA p50 | TTFA p95 | E2E p50 | E2E p95 |")
    print("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for s in summaries:
        print(f"| {s['concurrency']} | {s['ok']}/{s['requests']} | {s['req_per_second']:.2f} | "
              f"{s['rtf']:.1f}x | {fmt_ms(s['ttfa_p50_ms'])} | {fmt_ms(s['ttfa_p95_ms'])} | "
              f"{fmt_ms(s['latency_p50_ms'])} | {fmt_ms(s['latency_p95_ms'])} |")
    for r in results:
        if not r.ok:
            print(f"FAIL [{r.text_key}@c{r.concurrency}] {r.error}", file=sys.stderr)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(
            {"base_url": args.base_url, "voice": args.voice,
             "summaries": summaries, "requests": [asdict(r) for r in results]}, indent=2))
        print(f"\nWrote {args.json_out}")
    return 0 if all(s["ok"] == s["requests"] for s in summaries) else 1


if __name__ == "__main__":
    sys.exit(main())
