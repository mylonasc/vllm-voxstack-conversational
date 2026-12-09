#!/usr/bin/env python3
"""Benchmark a streaming/offline STT endpoint for this stack.

Backends spoken::

* ``vllm``  - ``POST /v1/audio/transcriptions`` multipart (OpenAI audio API).
              Works against vLLM (Cohere Transcribe 2.0, ...) and the
              gateway's batch transcription endpoint.
* ``voxtral`` - vLLM realtime WebSocket (``/v1/realtime``): the stack's own
              STT path (gateway batch + streaming).  Use against the Voxtral
              engine for the incumbent baseline.
* ``crisp`` - local GGUF through the ``crispasr`` Python package (CPU/GPU,
              no server).  Runs sequentially; ``--concurrency`` is ignored.

For every clip it records end-to-end latency, audio duration, real-time factor
(RTFx = audio / latency) and word/character error rate against the manifest
reference, then reports percentiles, overall WER/CER and per-language WER as
JSON and a Markdown table.

Example::

    python benchmarks/stt/fetch_dataset.py --languages en_us,de_de,el_gr
    python benchmarks/stt/bench_stt.py --backend vllm \\
      --base-url http://127.0.0.1:8000 --model cohere \\
      --manifest benchmarks/stt/data/manifest.jsonl \\
      --json-out benchmarks/stt/results/cohere-vllm.json
    python benchmarks/stt/bench_stt.py --backend crisp \\
      --crisp-model ~/models/cohere-transcribe-2-q8_0.gguf \\
      --manifest benchmarks/stt/data/manifest.jsonl \\
      --json-out benchmarks/stt/results/cohere-crisp-q8.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import statistics
import struct
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

_HERE_PARENT = Path(__file__).resolve().parent
if str(_HERE_PARENT) not in sys.path:
    sys.path.insert(0, str(_HERE_PARENT))

from wavutil import duration_seconds, read_wav, resample

try:
    import httpx
except ImportError:  # crisp-only environments may not have it
    httpx = None  # type: ignore[assignment]

# --------------------------------------------------------------------------
# Text normalisation + error rates
# --------------------------------------------------------------------------

_PUNCT_RE = re.compile(r"[^\w\s']", re.UNICODE)


def normalize(text: str) -> str:
    """Lowercase, strip punctuation/diacritics-insensitive whitespace collapse."""
    text = text.lower()
    text = _PUNCT_RE.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


def _levenshtein(ref: list[str], hyp: list[str]) -> int:
    if len(ref) < len(hyp):
        ref, hyp = hyp, ref
    previous = list(range(len(hyp) + 1))
    for i, rc in enumerate(ref, 1):
        current = [i]
        for j, hc in enumerate(hyp, 1):
            cost = 0 if rc == hc else 1
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + cost))
        previous = current
    return previous[-1]


def wer(reference: str, hypothesis: str) -> tuple[float, int, int]:
    """Return (rate, errors, reference words) on normalised text."""
    ref, hyp = normalize(reference).split(), normalize(hypothesis).split()
    if not ref:
        return (0.0 if not hyp else 1.0, len(hyp), 0)
    return (_levenshtein(ref, hyp) / len(ref), _levenshtein(ref, hyp), len(ref))


def cer(reference: str, hypothesis: str) -> tuple[float, int, int]:
    ref = normalize(reference).replace(" ", "")
    hyp = normalize(hypothesis).replace(" ", "")
    if not ref:
        return (0.0 if not hyp else 1.0, len(hyp), 0)
    return (
        _levenshtein(list(ref), list(hyp)) / len(ref),
        _levenshtein(list(ref), list(hyp)),
        len(ref),
    )


def wav_duration(payload: bytes) -> float | None:
    try:
        return duration_seconds(payload)
    except (ValueError, struct.error):
        return None


# --------------------------------------------------------------------------
# Results
# --------------------------------------------------------------------------


@dataclass
class Result:
    id: str
    language: str
    style: str
    ok: bool = False
    error: str | None = None
    status: int | None = None
    latency_ms: float | None = None
    audio_seconds: float | None = None
    realtime_factor: float | None = None
    hypothesis: str = ""
    reference: str = ""
    wer: float | None = None
    cer: float | None = None


@dataclass
class Aggregate:
    requests: int = 0
    ok: int = 0
    failed: int = 0
    wall_seconds: float = 0.0
    audio_seconds: float = 0.0
    req_per_second: float = 0.0
    realtime_factor: float = 0.0
    overall_wer: float | None = None
    mean_wer: float | None = None
    overall_cer: float | None = None
    latency_p50_ms: float | None = None
    latency_p95_ms: float | None = None
    latency_mean_ms: float | None = None
    wer_by_language: dict[str, float] = field(default_factory=dict)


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


def summarise(results: list[Result], wall: float) -> Aggregate:
    agg = Aggregate(requests=len(results))
    good = [r for r in results if r.ok]
    agg.ok = len(good)
    agg.failed = len(results) - agg.ok
    agg.wall_seconds = wall
    agg.audio_seconds = sum(r.audio_seconds or 0.0 for r in good)
    if wall > 0:
        agg.req_per_second = agg.ok / wall
        agg.realtime_factor = agg.audio_seconds / wall
    total_errors = 0
    total_words = 0
    total_char_errors = 0
    total_chars = 0
    wers: list[float] = []
    for record in results:
        if record.reference:
            _, errors, _ = wer(record.reference, record.hypothesis if record.ok else "")
            total_errors += errors
            total_words += len(normalize(record.reference).split())
            _, char_errors, _ = cer(record.reference, record.hypothesis if record.ok else "")
            total_char_errors += char_errors
            total_chars += len(normalize(record.reference).replace(" ", ""))
        if record.ok and record.wer is not None:
            wers.append(record.wer)
    if total_words:
        agg.overall_wer = total_errors / total_words
    if total_chars:
        agg.overall_cer = total_char_errors / total_chars
    if wers:
        agg.mean_wer = statistics.fmean(wers)
    latencies = [r.latency_ms for r in good if r.latency_ms is not None]
    agg.latency_p50_ms = percentile(latencies, 50)
    agg.latency_p95_ms = percentile(latencies, 95)
    agg.latency_mean_ms = statistics.fmean(latencies) if latencies else None
    by_lang: dict[str, list[Result]] = {}
    for record in good:
        by_lang.setdefault(record.language, []).append(record)
    for language, items in sorted(by_lang.items()):
        errors = 0
        words = 0
        for record in items:
            _, error_count, _ = wer(record.reference, record.hypothesis)
            errors += error_count
            words += len(normalize(record.reference).split())
        if words:
            agg.wer_by_language[language] = errors / words
    return agg


# --------------------------------------------------------------------------
# vLLM backend
# --------------------------------------------------------------------------


async def run_one_vllm(
    client: httpx.AsyncClient,
    base_url: str,
    model: str,
    clip: dict[str, Any],
    audio: bytes,
    language: str | None,
    timeout: float,
) -> Result:
    result = Result(
        id=str(clip["id"]),
        language=str(clip.get("language", "")),
        style=str(clip.get("style", "")),
        reference=str(clip.get("reference", "")),
    )
    result.audio_seconds = wav_duration(audio) or float(clip.get("duration_seconds") or 0)
    files = {"file": (f'{clip["id"]}.wav', audio, "audio/wav")}
    data: dict[str, str] = {"model": model, "response_format": "json"}
    lang = None if language == "auto" else (language or clip.get("language"))
    if lang:
        data["language"] = str(lang)
    start = time.perf_counter()
    try:
        response = await client.post(
            f"{base_url.rstrip('/')}/v1/audio/transcriptions",
            files=files,
            data=data,
            timeout=httpx.Timeout(timeout),
        )
        result.status = response.status_code
        elapsed_ms = (time.perf_counter() - start) * 1000
        if response.status_code != 200:
            result.error = f"HTTP {response.status_code}: {response.text[:300]!r}"
            return result
        try:
            payload = response.json()
        except ValueError:
            result.error = f"non-JSON response: {response.text[:200]!r}"
            return result
        hypothesis = str(payload.get("text", ""))
        result.ok = True
        result.hypothesis = hypothesis
        result.latency_ms = elapsed_ms
        if result.audio_seconds:
            result.realtime_factor = result.audio_seconds / (elapsed_ms / 1000)
        rate, _, _ = wer(result.reference, hypothesis)
        result.wer = rate
        rate_c, _, _ = cer(result.reference, hypothesis)
        result.cer = rate_c
    except Exception as exc:  # noqa: BLE001 - report any transport failure
        result.error = f"{type(exc).__name__}: {exc}"
    return result


async def benchmark_vllm(
    base_url: str,
    model: str,
    clips: list[tuple[dict[str, Any], bytes]],
    language: str | None,
    concurrency: int,
    timeout: float,
) -> tuple[list[Result], float]:
    semaphore = asyncio.Semaphore(max(1, concurrency))
    limits = httpx.Limits(max_connections=None, max_keepalive_connections=None)
    async with httpx.AsyncClient(limits=limits) as client:
        # Warm-up on the first clip (pays HTTP + model-graph setup).
        if clips:
            first_clip, first_audio = clips[0]
            await run_one_vllm(client, base_url, model, first_clip, first_audio, language, timeout)

        async def guarded(item: tuple[dict[str, Any], bytes]) -> Result:
            clip, audio = item
            async with semaphore:
                return await run_one_vllm(client, base_url, model, clip, audio, language, timeout)

        started = time.perf_counter()
        results = await asyncio.gather(*(guarded(item) for item in clips))
        wall = time.perf_counter() - started
        return list(results), wall


# --------------------------------------------------------------------------
# crispasr (local GGUF) backend
# --------------------------------------------------------------------------


def benchmark_crisp(
    gguf: Path,
    clips: list[tuple[dict[str, Any], bytes]],
    language: str | None,
    threads: int,
) -> tuple[list[Result], float]:
    import numpy as np

    try:
        import crispasr
    except ImportError:
        print("crispasr is required: pip install crispasr", file=sys.stderr)
        sys.exit(2)

    print(f"loading {gguf} ...", flush=True)
    session = crispasr.Session(str(gguf), n_threads=threads)
    print(f"crispasr backend: {session.backend}", flush=True)

    # Warm-up on the first clip.
    results: list[Result] = []
    started = time.perf_counter()
    for clip, audio in clips:
        result = Result(
            id=str(clip["id"]),
            language=str(clip.get("language", "")),
            style=str(clip.get("style", "")),
            reference=str(clip.get("reference", "")),
        )
        result.audio_seconds = wav_duration(audio) or float(clip.get("duration_seconds") or 0)
        try:
            samples, rate, _ = read_wav(audio)
            pcm = resample(samples, rate, 16000)
            lang = None if language == "auto" else (language or clip.get("language") or None)
            begin = time.perf_counter()
            segments = session.transcribe(np.asarray(pcm, dtype=np.float32), language=lang)
            elapsed_ms = (time.perf_counter() - begin) * 1000
            hypothesis = " ".join(seg.text.strip() for seg in segments).strip()
            result.ok = True
            result.status = 200
            result.hypothesis = hypothesis
            result.latency_ms = elapsed_ms
            if result.audio_seconds:
                result.realtime_factor = result.audio_seconds / (elapsed_ms / 1000)
            rate, _, _ = wer(result.reference, hypothesis)
            result.wer = rate
            rate_c, _, _ = cer(result.reference, hypothesis)
            result.cer = rate_c
        except Exception as exc:  # noqa: BLE001 - report any runtime failure
            result.error = f"{type(exc).__name__}: {exc}"
        results.append(result)
        marker = "ok" if result.ok else f"FAIL {result.error}"
        print(
            f'[{result.id}] {marker} '
            f'{fmt(result.latency_ms)} RTF={result.realtime_factor or 0:.1f}x '
            f'WER={result.wer if result.wer is not None else "-"}',
            flush=True,
        )
    wall = time.perf_counter() - started
    session.close()
    return results, wall


# --------------------------------------------------------------------------
# voxtral backend (vLLM realtime WebSocket — the stack's own STT path)
# --------------------------------------------------------------------------


def _ws_url(base_url: str) -> str:
    base = base_url.rstrip("/")
    if base.startswith("http://"):
        return "ws://" + base[len("http://"):] + "/v1/realtime"
    if base.startswith("https://"):
        return "wss://" + base[len("https://"):] + "/v1/realtime"
    if base.startswith(("ws://", "wss://")):
        return base.rstrip("/") + "/v1/realtime"
    return "ws://" + base + "/v1/realtime"


async def run_one_voxtral(
    base_url: str,
    model: str,
    clip: dict[str, Any],
    audio: bytes,
    language: str | None,
    timeout: float,
) -> Result:
    import base64
    import struct as _struct

    from websockets.asyncio.client import connect

    result = Result(
        id=str(clip["id"]),
        language=str(clip.get("language", "")),
        style=str(clip.get("style", "")),
        reference=str(clip.get("reference", "")),
    )
    try:
        samples, rate, _ = read_wav(audio)
        pcm16 = _struct.pack(
            f"<{len(samples)}h",
            *(max(-32768, min(32767, int(round(s * 32767)))) for s in resample(samples, rate, 16000)),
        )
    except ValueError as exc:
        result.error = f"audio decode: {exc}"
        return result
    result.audio_seconds = len(pcm16) / 2 / 16000

    start = time.perf_counter()
    try:
        async with connect(
            _ws_url(base_url),
            max_size=16 * 1024 * 1024,
            open_timeout=timeout,
        ) as connection:
            event = json.loads(await asyncio.wait_for(connection.recv(), timeout))
            if event.get("type") != "session.created":
                result.error = f"handshake: {str(event)[:200]!r}"
                return result
            update: dict[str, Any] = {"type": "session.update", "model": model}
            lang = None if language == "auto" else (language or clip.get("language"))
            if lang:
                update["language"] = str(lang)
            await connection.send(json.dumps(update))
            await connection.send(json.dumps({"type": "input_audio_buffer.commit"}))
            for offset in range(0, len(pcm16), 4096):
                await connection.send(
                    json.dumps(
                        {
                            "type": "input_audio_buffer.append",
                            "audio": base64.b64encode(
                                pcm16[offset : offset + 4096]
                            ).decode("ascii"),
                        }
                    )
                )
            await connection.send(json.dumps({"type": "input_audio_buffer.commit", "final": True}))
            text = ""
            while True:
                raw = await asyncio.wait_for(connection.recv(), timeout)
                if isinstance(raw, bytes):
                    raw = raw.decode("utf-8", "replace")
                try:
                    payload = json.loads(raw)
                except ValueError:
                    continue
                if not isinstance(payload, dict):
                    continue
                kind = payload.get("type")
                if kind == "transcription.done":
                    text = str(payload.get("text", ""))
                    break
                if kind == "error":
                    result.error = f"upstream: {str(payload.get('error'))[:300]!r}"
                    return result
    except Exception as exc:  # noqa: BLE001 - report any transport failure
        result.error = f"{type(exc).__name__}: {exc}"
        return result

    elapsed_ms = (time.perf_counter() - start) * 1000
    result.ok = True
    result.status = 200
    result.hypothesis = text
    result.latency_ms = elapsed_ms
    if result.audio_seconds:
        result.realtime_factor = result.audio_seconds / (elapsed_ms / 1000)
    rate, _, _ = wer(result.reference, text)
    result.wer = rate
    rate_c, _, _ = cer(result.reference, text)
    result.cer = rate_c
    return result


async def benchmark_voxtral(
    base_url: str,
    model: str,
    clips: list[tuple[dict[str, Any], bytes]],
    language: str | None,
    concurrency: int,
    timeout: float,
) -> tuple[list[Result], float]:
    semaphore = asyncio.Semaphore(max(1, concurrency))
    # Warm-up on the first clip.
    if clips:
        first_clip, first_audio = clips[0]
        await run_one_voxtral(base_url, model, first_clip, first_audio, language, timeout)

    async def guarded(item: tuple[dict[str, Any], bytes]) -> Result:
        clip, audio = item
        async with semaphore:
            return await run_one_voxtral(base_url, model, clip, audio, language, timeout)

    started = time.perf_counter()
    results = await asyncio.gather(*(guarded(item) for item in clips))
    wall = time.perf_counter() - started
    return list(results), wall


# --------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------


def fmt(value: float | None) -> str:
    return "-" if value is None else f"{value:.0f}ms"


def markdown(backend: str, model: str, agg: Aggregate) -> str:
    lines = [
        f"### {backend} — `{model}`",
        "",
        f"clips {agg.ok}/{agg.requests} ok, wall {agg.wall_seconds:.1f}s, "
        f"audio {agg.audio_seconds:.1f}s, req/s {agg.req_per_second:.2f}, "
        f"RTF {agg.realtime_factor:.1f}x",
        f"overall WER {(agg.overall_wer * 100) if agg.overall_wer is not None else float('nan'):.2f}%, "
        f"mean WER {(agg.mean_wer * 100) if agg.mean_wer is not None else float('nan'):.2f}%, "
        f"overall CER {(agg.overall_cer * 100) if agg.overall_cer is not None else float('nan'):.2f}%",
        f"latency p50 {fmt(agg.latency_p50_ms)} p95 {fmt(agg.latency_p95_ms)} "
        f"mean {fmt(agg.latency_mean_ms)}",
    ]
    if agg.wer_by_language:
        lines.append("")
        lines.append("| Language | WER |")
        lines.append("| --- | ---: |")
        for language, rate in sorted(agg.wer_by_language.items()):
            lines.append(f"| {language} | {rate * 100:.2f}% |")
    return "\n".join(lines)


def load_manifest(manifest: Path, data_dir: Path, max_clips: int) -> list[tuple[dict[str, Any], bytes]]:
    records = [
        json.loads(line) for line in manifest.read_text().splitlines() if line.strip()
    ]
    if max_clips > 0:
        records = records[:max_clips]
    clips: list[tuple[dict[str, Any], bytes]] = []
    for record in records:
        audio_path = data_dir / str(record["audio"])
        clips.append((record, audio_path.read_bytes()))
    return clips


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--backend", required=True, choices=["vllm", "crisp", "voxtral"],
        help="vllm: OpenAI /v1/audio/transcriptions; crisp: local GGUF; "
        "voxtral: vLLM realtime WebSocket (the stack's STT path)",
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="cohere")
    parser.add_argument("--manifest", type=Path, default=Path(__file__).parent / "data" / "manifest.jsonl")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--language", default=None, help="override per-clip language (ISO-639-1); \"auto\" omits the field")
    parser.add_argument("--concurrency", default=1, type=int)
    parser.add_argument("--max-clips", default=0, type=int, help="limit clips (0 = all)")
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--crisp-model", type=Path, default=None)
    parser.add_argument("--crisp-threads", type=int, default=8)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args(argv)

    manifest: Path = args.manifest
    data_dir = args.data_dir or manifest.parent
    clips = load_manifest(manifest, data_dir, args.max_clips)
    print(f"loaded {len(clips)} clips from {manifest}", flush=True)

    if args.backend == "vllm":
        results, wall = asyncio.run(
            benchmark_vllm(args.base_url, args.model, clips, args.language, args.concurrency, args.timeout)
        )
    elif args.backend == "voxtral":
        try:
            import websockets  # noqa: F401
        except ImportError:
            print("websockets is required: pip install -r benchmarks/stt/requirements.txt", file=sys.stderr)
            return 2
        results, wall = asyncio.run(
            benchmark_voxtral(
                args.base_url, args.model, clips, args.language, args.concurrency, args.timeout
            )
        )
    else:
        if not args.crisp_model:
            print("--crisp-model is required for the crisp backend", file=sys.stderr)
            return 2
        if args.concurrency != 1:
            print("crisp backend runs sequentially; ignoring --concurrency", file=sys.stderr)
        results, wall = benchmark_crisp(args.crisp_model, clips, args.language, args.crisp_threads)

    agg = summarise(results, wall)
    label = args.model if args.backend in ("vllm", "voxtral") else str(args.crisp_model)
    report = markdown(args.backend, label, agg)
    print("\n" + report)
    for result in results:
        if not result.ok:
            print(f"FAIL [{result.id}] {result.error}", file=sys.stderr)
    if args.json_out:
        payload = {
            "backend": args.backend,
            "base_url": args.base_url if args.backend == "vllm" else None,
            "model": label,
            "manifest": str(manifest),
            "aggregate": asdict(agg),
            "requests": [asdict(r) for r in results],
        }
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2))
        print(f"\nWrote {args.json_out}")
    return 0 if agg.failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
