#!/usr/bin/env python3
"""Benchmark a streaming TTS endpoint (vLLM-Omni or VoxServe).

The client speaks the three request shapes this stack and VoxServe expose:

* ``vllm``        - ``POST /v1/audio/speech`` with an OpenAI JSON body (WAV).
* ``vllm-stream`` - the same endpoint with ``stream: true`` (SSE + base64 PCM).
* ``vox-openai``  - VoxServe's OpenAI-compatible endpoint (raw PCM).
* ``vox-generate``- VoxServe's native ``POST /generate`` multipart endpoint (WAV).

For every request it records time-to-first-response-byte, time-to-first-audio
byte, end-to-end latency, generated audio duration and real-time factor, then
reports percentiles per concurrency level as JSON and a Markdown table.

Example::

    python benchmarks/voxserve/bench_tts.py \
      --backend vllm --base-url http://127.0.0.1:8002 \
      --model Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice \
      --concurrency 1,2,4 --requests 8 --warmup 1 \
      --json-out /tmp/vllm.json
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import statistics
import struct
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import httpx

# Texts roughly match what a voice agent synthesises: one short sentence,
# a couple of sentences, and a paragraph.  The same list is used for both
# backends so the comparison is apples-to-apples.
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


@dataclass
class WavFormat:
    sample_rate: int = 24000
    channels: int = 1
    sample_width: int = 2
    data_offset: int | None = None
    data_size: int | None = None


def parse_wav_header(buf: bytes) -> WavFormat | None:
    """Parse enough of a (possibly streaming) WAV header to locate audio data."""
    if len(buf) < 12 or buf[:4] not in (b"RIFF", b"RF64") or buf[8:12] != b"WAVE":
        return None
    fmt = WavFormat()
    pos = 12
    while pos + 8 <= len(buf):
        chunk_id = buf[pos : pos + 4]
        (chunk_size,) = struct.unpack("<I", buf[pos + 4 : pos + 8])
        body = pos + 8
        if chunk_id == b"fmt ":
            if body + 16 > len(buf):
                return None
            audio_format, channels, rate, _byte_rate, _align, bits = struct.unpack(
                "<HHIIHH", buf[body : body + 16]
            )
            fmt.channels = channels
            fmt.sample_rate = rate
            fmt.sample_width = max(1, bits // 8)
        elif chunk_id == b"data":
            fmt.data_offset = body
            # 0 / 0xFFFFFFFF means "unknown length" in a streaming response.
            fmt.data_size = None if chunk_size in (0, 0xFFFFFFFF) else chunk_size
            return fmt
        pos = body + chunk_size + (chunk_size & 1)
    return None


@dataclass
class Result:
    text_key: str
    concurrency: int
    ok: bool = False
    error: str | None = None
    status: int | None = None
    content_type: str | None = None
    first_byte_ms: float | None = None
    first_audio_ms: float | None = None
    total_ms: float | None = None
    audio_seconds: float | None = None
    realtime_factor: float | None = None
    bytes_received: int = 0


@dataclass
class Aggregate:
    concurrency: int
    requests: int = 0
    ok: int = 0
    failed: int = 0
    wall_seconds: float = 0.0
    audio_seconds: float = 0.0
    req_per_second: float = 0.0
    realtime_factor: float = 0.0
    ttfa_p50_ms: float | None = None
    ttfa_p95_ms: float | None = None
    ttfa_mean_ms: float | None = None
    latency_p50_ms: float | None = None
    latency_p95_ms: float | None = None
    latency_mean_ms: float | None = None
    first_byte_p50_ms: float | None = None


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


def build_request(
    backend: str, base_url: str, model: str, voice: str, language: str, text: str
) -> tuple[str, dict[str, Any], dict[str, Any]]:
    url = f"{base_url.rstrip('/')}/v1/audio/speech"
    headers = {"accept": "*/*"}
    if backend == "vllm":
        payload: dict[str, Any] = {
            "model": model,
            "input": text,
            "voice": voice,
            "response_format": "wav",
        }
        return url, {"json": payload, "headers": headers}, {}
    if backend == "vllm-stream":
        payload = {
            "model": model,
            "input": text,
            "voice": voice,
            "response_format": "wav",
            "stream": True,
        }
        return url, {"json": payload, "headers": headers}, {"sse": True}
    if backend == "vox-openai":
        payload = {
            "model": model,
            "input": text,
            "voice": voice,
            "language": language,
            "response_format": "pcm",
            "stream": True,
        }
        return url, {"json": payload, "headers": headers}, {}
    if backend == "vox-generate":
        multipart = {
            "text": text,
            "streaming": "true",
            "language": language,
        }
        # VoxServe's /generate takes `speaker` for the CustomVoice model.
        multipart["speaker"] = voice
        return (
            f"{base_url.rstrip('/')}/generate",
            {"data": multipart, "headers": headers},
            {"multipart": True},
        )
    raise ValueError(f"unknown backend {backend!r}")


async def run_one(
    client: httpx.AsyncClient,
    backend: str,
    base_url: str,
    model: str,
    voice: str,
    language: str,
    text_key: str,
    concurrency: int,
    timeout: float,
) -> Result:
    result = Result(text_key=text_key, concurrency=concurrency)
    url, kwargs, meta = build_request(
        backend, base_url, model, voice, language, TEXTS[text_key]
    )
    start = time.perf_counter()
    first_byte: float | None = None
    first_audio: float | None = None
    header = b""
    wav = WavFormat()
    wav_header_known = False
    audio_bytes = 0
    content_type = None
    sse_pending = b""
    sse_decoded = b""
    sse_header_len: int | None = None

    def consume_sse_event(payload: bytes, now: float) -> None:
        """Feed one SSE ``data:`` payload into the timing bookkeeping."""
        nonlocal first_audio, sse_decoded, sse_header_len, audio_bytes
        # One SSE frame may carry ``event:`` and ``data:`` lines; take the data.
        line = next(
            (ln for ln in payload.splitlines() if ln.startswith(b"data:")), None
        )
        if line is None:
            return
        try:
            event = json.loads(line[5:].strip())
        except json.JSONDecodeError:
            return
        encoded = event.get("audio") or ""
        if not encoded:
            return
        chunk = base64.b64decode(encoded)
        if event.get("sample_rate"):
            wav.sample_rate = int(event["sample_rate"])
        wav.channels = int(event.get("channels") or 1)
        wav.sample_width = 2
        if sse_header_len is None:
            sse_decoded += chunk
            parsed = parse_wav_header(sse_decoded)
            if parsed is not None and parsed.data_offset is not None:
                sse_header_len = parsed.data_offset
                audio_bytes = max(0, len(sse_decoded) - sse_header_len)
                if audio_bytes and first_audio is None:
                    first_audio = now
        else:
            audio_bytes += len(chunk)
            if first_audio is None:
                first_audio = now

    try:
        async with client.stream(
            "POST", url, timeout=httpx.Timeout(timeout), **kwargs
        ) as response:
            result.status = response.status_code
            content_type = response.headers.get("content-type", "")
            result.content_type = content_type
            if response.status_code != 200:
                body = (await response.aread())[:500]
                result.error = f"HTTP {response.status_code}: {body!r}"
                return result

            is_wav = "wav" in content_type.lower()
            is_sse = meta.get("sse") or "text/event-stream" in content_type.lower()
            async for chunk in response.aiter_raw():
                now = time.perf_counter()
                if not chunk:
                    continue
                if first_byte is None:
                    first_byte = now
                result.bytes_received += len(chunk)

                if is_sse:
                    sse_pending += chunk
                    while b"\n\n" in sse_pending:
                        frame, sse_pending = sse_pending.split(b"\n\n", 1)
                        consume_sse_event(frame, now)
                elif is_wav:
                    if not wav_header_known:
                        header += chunk
                        parsed = parse_wav_header(header)
                        if parsed is not None and parsed.data_offset is not None:
                            wav = parsed
                            wav_header_known = True
                            remainder = header[wav.data_offset :]
                            if len(header) < wav.data_offset:
                                continue
                            if remainder:
                                if first_audio is None:
                                    first_audio = now
                                audio_bytes += len(remainder)
                        continue
                    if first_audio is None:
                        first_audio = now
                    audio_bytes += len(chunk)
                else:
                    if first_audio is None:
                        first_audio = now
                    audio_bytes += len(chunk)

        if is_sse and sse_pending:
            consume_sse_event(sse_pending, time.perf_counter())
        end = time.perf_counter()
    except Exception as exc:  # noqa: BLE001 - report any transport failure
        result.error = f"{type(exc).__name__}: {exc}"
        return result

    result.ok = True
    result.first_byte_ms = (first_byte - start) * 1000 if first_byte else None
    result.first_audio_ms = (first_audio - start) * 1000 if first_audio else None
    result.total_ms = (end - start) * 1000

    if is_wav and not wav_header_known:
        # The whole body arrived in one piece; parse it after the fact.
        parsed = parse_wav_header(header)
        if parsed is not None and parsed.data_offset is not None:
            wav = parsed
            audio_bytes = max(0, len(header) - parsed.data_offset)

    bytes_per_second = wav.sample_rate * wav.channels * wav.sample_width
    if audio_bytes and bytes_per_second:
        result.audio_seconds = audio_bytes / bytes_per_second
        elapsed = (end - start) or 1e-9
        result.realtime_factor = result.audio_seconds / elapsed
    return result


def summarise(concurrency: int, results: list[Result], wall: float) -> Aggregate:
    agg = Aggregate(concurrency=concurrency)
    agg.requests = len(results)
    good = [r for r in results if r.ok]
    agg.ok = len(good)
    agg.failed = len(results) - agg.ok
    agg.wall_seconds = wall
    agg.audio_seconds = sum(r.audio_seconds or 0.0 for r in good)
    if wall > 0:
        agg.req_per_second = agg.ok / wall
        agg.realtime_factor = agg.audio_seconds / wall

    ttfa = [r.first_audio_ms for r in good if r.first_audio_ms is not None]
    first_byte = [r.first_byte_ms for r in good if r.first_byte_ms is not None]
    latency = [r.total_ms for r in good if r.total_ms is not None]
    agg.ttfa_p50_ms = percentile(ttfa, 50)
    agg.ttfa_p95_ms = percentile(ttfa, 95)
    agg.ttfa_mean_ms = statistics.fmean(ttfa) if ttfa else None
    agg.first_byte_p50_ms = percentile(first_byte, 50)
    agg.latency_p50_ms = percentile(latency, 50)
    agg.latency_p95_ms = percentile(latency, 95)
    agg.latency_mean_ms = statistics.fmean(latency) if latency else None
    return agg


async def benchmark(
    backend: str,
    base_url: str,
    model: str,
    voice: str,
    language: str,
    concurrency_levels: list[int],
    requests: int,
    warmup: int,
    timeout: float,
) -> tuple[list[Aggregate], list[Result]]:
    semaphore = asyncio.Semaphore(1)  # replaced per level
    limits = httpx.Limits(max_connections=None, max_keepalive_connections=None)
    async with httpx.AsyncClient(limits=limits) as client:
        # Warm-up (also pays HTTP connection + CUDA graph setup).
        for key in list(TEXTS)[: max(1, warmup)]:
            await run_one(
                client, backend, base_url, model, voice, language, key,
                concurrency=0, timeout=timeout,
            )

        aggregates: list[Aggregate] = []
        all_results: list[Result] = []
        for level in concurrency_levels:
            semaphore = asyncio.Semaphore(level)
            keys = list(TEXTS) * ((requests + len(TEXTS) - 1) // len(TEXTS))
            keys = keys[:requests]

            async def guarded(key: str) -> Result:
                async with semaphore:
                    return await run_one(
                        client, backend, base_url, model, voice, language, key,
                        concurrency=level, timeout=timeout,
                    )

            started = time.perf_counter()
            results = await asyncio.gather(*(guarded(k) for k in keys))
            wall = time.perf_counter() - started
            agg = summarise(level, results, wall)
            aggregates.append(agg)
            all_results.extend(results)
            print(
                f"[concurrency={level}] ok={agg.ok}/{agg.requests} "
                f"req/s={agg.req_per_second:.2f} RTF={agg.realtime_factor:.2f}x "
                f"TTFA p50={fmt(agg.ttfa_p50_ms)} p95={fmt(agg.ttfa_p95_ms)} "
                f"e2e p50={fmt(agg.latency_p50_ms)}",
                flush=True,
            )
        return aggregates, all_results


def fmt(value: float | None) -> str:
    return "-" if value is None else f"{value:.0f}ms"


def markdown(backend: str, base_url: str, model: str, aggs: list[Aggregate]) -> str:
    lines = [
        f"### {backend} — `{model}` @ {base_url}",
        "",
        "| Concurrency | OK | req/s | RTF | TTFA p50 | TTFA p95 | E2E p50 | E2E p95 |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for a in aggs:
        lines.append(
            f"| {a.concurrency} | {a.ok}/{a.requests} | {a.req_per_second:.2f} | "
            f"{a.realtime_factor:.2f}x | {fmt(a.ttfa_p50_ms)} | {fmt(a.ttfa_p95_ms)} | "
            f"{fmt(a.latency_p50_ms)} | {fmt(a.latency_p95_ms)} |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--backend",
        required=True,
        choices=["vllm", "vllm-stream", "vox-openai", "vox-generate"],
    )
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", default="Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice")
    parser.add_argument("--voice", default="ryan")
    parser.add_argument("--language", default="english")
    parser.add_argument(
        "--concurrency", default="1,2,4", help="comma-separated levels (default 1,2,4)"
    )
    parser.add_argument(
        "--requests", type=int, default=9, help="requests per concurrency level"
    )
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args(argv)

    levels = [int(x) for x in args.concurrency.split(",") if x.strip()]
    aggs, results = asyncio.run(
        benchmark(
            args.backend,
            args.base_url,
            args.model,
            args.voice,
            args.language,
            levels,
            args.requests,
            args.warmup,
            args.timeout,
        )
    )
    report = markdown(args.backend, args.base_url, args.model, aggs)
    print("\n" + report)
    if args.json_out:
        payload = {
            "backend": args.backend,
            "base_url": args.base_url,
            "model": args.model,
            "voice": args.voice,
            "aggregates": [asdict(a) for a in aggs],
            "requests": [asdict(r) for r in results],
        }
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2))
        print(f"\nWrote {args.json_out}")
    return 0 if all(a.failed == 0 for a in aggs) else 1


if __name__ == "__main__":
    sys.exit(main())
