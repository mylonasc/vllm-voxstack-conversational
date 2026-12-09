#!/usr/bin/env python3
"""Benchmark the Nemotron streaming-ASR spike server (GPU).

Drives ``server.py`` (OpenAI transcriptions contract + ``chunk_ms``) over
English FLEURS clips (the model is English-only) at the 160/560/1120 ms
cache-aware operating points, at concurrency 1 and 4. Reports WER,
end-to-end latency, time-to-first-partial (server-measured) and RTF.

Example::

    python server.py --device cuda --port 8018 &
    python bench_nemotron.py --manifest <002 manifest> --data-dir <002 data> \\
        --base-url http://127.0.0.1:8018 --chunk-ms 560 --concurrency 1,4 \\
        --json-out results/nemotron-560.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import httpx  # noqa: E402


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s']", " ", text.lower())).strip()


def edits(ref: list, hyp: list) -> int:
    prev = list(range(len(hyp) + 1))
    for i, rc in enumerate(ref, 1):
        cur = [i]
        for j, hc in enumerate(hyp, 1):
            cost = 0 if rc == hc else 1
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost))
        prev = cur
    return prev[-1]


def wer(reference: str, hypothesis: str) -> float:
    ref, hyp = normalize(reference).split(), normalize(hypothesis).split()
    if not ref:
        return 0.0 if not hyp else 1.0
    return edits(ref, hyp) / len(ref)


def cer(reference: str, hypothesis: str) -> float:
    ref = normalize(reference).replace(" ", "")
    hyp = normalize(hypothesis).replace(" ", "")
    if not ref:
        return 0.0 if not hyp else 1.0
    return edits(list(ref), list(hyp)) / len(ref)


@dataclass
class Result:
    id: str
    language: str
    style: str
    ok: bool = False
    error: str | None = None
    latency_ms: float | None = None
    first_partial_ms: float | None = None
    audio_seconds: float | None = None
    realtime_factor: float | None = None
    hypothesis: str = ""
    reference: str = ""
    wer: float | None = None
    cer: float | None = None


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


async def run_one(
    client: httpx.AsyncClient,
    base_url: str,
    clip: dict,
    audio: bytes,
    language: str | None,
    timeout: float,
    chunk_ms: int = 560,
) -> Result:
    result = Result(
        id=str(clip["id"]),
        language=str(clip.get("language", "")),
        style=str(clip.get("style", "")),
        reference=str(clip.get("reference", "")),
    )
    from wavutil import duration_seconds

    try:
        result.audio_seconds = duration_seconds(audio)
    except ValueError:
        result.audio_seconds = float(clip.get("duration_seconds") or 0)
    files = {"file": (f"{clip['id']}.wav", audio, "audio/wav")}
    data: dict[str, str] = {
        "model": "nemotron-speech-streaming-en-0.6b",
        "chunk_ms": str(chunk_ms),
    }
    if language or clip.get("language"):
        data["language"] = str(language or clip.get("language"))
    start = time.perf_counter()
    try:
        response = await client.post(
            f"{base_url.rstrip('/')}/v1/audio/transcriptions",
            files=files,
            data=data,
            timeout=httpx.Timeout(timeout),
        )
        if response.status_code != 200:
            result.error = f"HTTP {response.status_code}: {response.text[:300]!r}"
            return result
        body = response.json()
        hypothesis = str(body.get("text", ""))
        first_partial = body.get("first_partial_ms")
        result.first_partial_ms = (
            float(first_partial) if first_partial is not None else None
        )
    except Exception as exc:  # noqa: BLE001
        result.error = f"{type(exc).__name__}: {exc}"
        return result
    elapsed_ms = (time.perf_counter() - start) * 1000
    result.ok = True
    result.hypothesis = hypothesis
    result.latency_ms = elapsed_ms
    if result.audio_seconds:
        result.realtime_factor = result.audio_seconds / (elapsed_ms / 1000)
    result.wer = wer(result.reference, hypothesis)
    result.cer = cer(result.reference, hypothesis)
    return result


async def benchmark(
    base_url: str,
    clips: list[tuple[dict, bytes]],
    language: str | None,
    levels: list[int],
    timeout: float,
    chunk_ms: int = 560,
) -> tuple[list[Result], float]:
    limits = httpx.Limits(max_connections=None, max_keepalive_connections=None)
    async with httpx.AsyncClient(limits=limits) as client:
        if clips:
            await run_one(
                client, base_url, clips[0][0], clips[0][1], language, timeout, chunk_ms
            )

        async def guarded(
            item: tuple[dict, bytes], semaphore: asyncio.Semaphore
        ) -> Result:
            clip, audio = item
            async with semaphore:
                return await run_one(
                    client, base_url, clip, audio, language, timeout, chunk_ms
                )

        results: list[Result] = []
        started = time.perf_counter()
        for level in levels:
            semaphore = asyncio.Semaphore(max(1, level))
            level_results = await asyncio.gather(
                *(guarded(item, semaphore) for item in clips)
            )
            results.extend(level_results)
            good = [r for r in level_results if r.ok]
            print(f"[c={level}] ok={len(good)}/{len(level_results)}", flush=True)
            for r in level_results:
                if not r.ok:
                    print(f"  FAIL [{r.id}] {r.error}", flush=True)
        wall = time.perf_counter() - started
        return results, wall


def summarise(results: list[Result], wall: float) -> dict[str, Any]:
    good = [r for r in results if r.ok]
    total_errors = 0
    total_words = 0
    total_cerr = 0
    total_chars = 0
    for r in good:
        ref_words = normalize(r.reference).split()
        hyp_words = normalize(r.hypothesis).split()
        total_errors += edits(ref_words, hyp_words)
        total_words += len(ref_words)
        ref_chars = normalize(r.reference).replace(" ", "")
        hyp_chars = normalize(r.hypothesis).replace(" ", "")
        total_cerr += edits(list(ref_chars), list(hyp_chars))
        total_chars += len(ref_chars)
    lat = [r.latency_ms for r in good if r.latency_ms is not None]
    fp = [r.first_partial_ms for r in good if r.first_partial_ms is not None]
    by_lang: dict[str, float] = {}
    for lang in sorted({r.language for r in good}):
        items = [r for r in good if r.language == lang]
        if lang == "ja":
            # Japanese is unsegmented: character error rate is the metric.
            errors = sum(
                edits(
                    list(normalize(r.reference).replace(" ", "")),
                    list(normalize(r.hypothesis).replace(" ", "")),
                )
                for r in items
            )
            chars = sum(len(normalize(r.reference).replace(" ", "")) for r in items)
            by_lang["ja (CER)"] = errors / chars if chars else 0.0
        else:
            errors = sum(
                edits(normalize(r.reference).split(), normalize(r.hypothesis).split())
                for r in items
            )
            words = sum(len(normalize(r.reference).split()) for r in items)
            by_lang[lang] = errors / words if words else 0.0
    audio = sum(r.audio_seconds or 0 for r in good)
    return {
        "requests": len(results),
        "ok": len(good),
        "req_per_second": len(good) / wall if wall else 0,
        "rtf": audio / wall if wall else 0,
        "overall_wer": total_errors / total_words if total_words else None,
        "overall_cer": total_cerr / total_chars if total_chars else None,
        "latency_p50_ms": percentile(lat, 50),
        "latency_p95_ms": percentile(lat, 95),
        "first_partial_p50_ms": percentile(fp, 50),
        "first_partial_p95_ms": percentile(fp, 95),
        "wer_by_language": by_lang,
    }


def load_manifest(manifest: Path, data_dir: Path) -> list[tuple[dict, bytes]]:
    out = []
    for line in manifest.read_text().splitlines():
        if line.strip():
            record = json.loads(line)
            out.append((record, (data_dir / record["audio"]).read_bytes()))
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default=None)
    parser.add_argument(
        "--manifest", type=Path, default=HERE / "data" / "manifest.jsonl"
    )
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--language", default=None)
    parser.add_argument("--concurrency", default="1,4")
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument(
        "--chunk-ms",
        type=int,
        default=560,
        help="cache-aware operating point: 80, 160, 560 or 1120",
    )
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args(argv)

    if not args.base_url:
        print("--base-url is required", file=sys.stderr)
        return 2
    data_dir = args.data_dir or args.manifest.parent
    clips = load_manifest(args.manifest, data_dir)
    if args.language:
        clips = [item for item in clips if item[0].get("language") == args.language]
    print(f"loaded {len(clips)} clips", flush=True)
    levels = [int(x) for x in args.concurrency.split(",") if x.strip()]
    results, wall = asyncio.run(
        benchmark(
            args.base_url, clips, args.language, levels, args.timeout, args.chunk_ms
        )
    )
    summary = summarise(results, wall)
    print("\n" + json.dumps(summary, indent=2))
    print(
        f"first-partial p50={summary['first_partial_p50_ms']:.0f}ms "
        f"p95={summary['first_partial_p95_ms']:.0f}ms"
    )
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(
                {
                    "base_url": args.base_url,
                    "summary": summary,
                    "requests": [asdict(r) for r in results],
                },
                indent=2,
            )
        )
        print(f"\nWrote {args.json_out}")
    return 0 if summary["ok"] == summary["requests"] else 1


if __name__ == "__main__":
    sys.exit(main())
