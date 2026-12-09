#!/usr/bin/env python3
"""Benchmark the Granite TurboCTC spike server (GPU + CPU) and its streaming proxy.

Drives ``server.py`` (OpenAI transcriptions contract) over the spike 004
eval set (en/de/ja FLEURS clips) at concurrency 1 and 4, reporting WER/CER,
latency and RTF.  A second mode decodes growing 2 s prefixes in-process to
proxy block-chunked streaming: time-to-first-partial and prefix-final WER.

Example::

    python server.py --device cuda --port 8007 &
    python bench_granite.py --base-url http://127.0.0.1:8007 \\
        --json-out results/granite-cuda.json
    python bench_granite.py --chunked --device cuda \\
        --json-out results/granite-chunked.json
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
    data: dict[str, str] = {"model": "granite-speech-5.0-470m-turboctc"}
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
        hypothesis = str(response.json().get("text", ""))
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
) -> tuple[list[Result], float]:
    limits = httpx.Limits(max_connections=None, max_keepalive_connections=None)
    async with httpx.AsyncClient(limits=limits) as client:
        if clips:
            await run_one(client, base_url, clips[0][0], clips[0][1], language, timeout)

        async def guarded(
            item: tuple[dict, bytes], semaphore: asyncio.Semaphore
        ) -> Result:
            clip, audio = item
            async with semaphore:
                return await run_one(client, base_url, clip, audio, language, timeout)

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
    for r in results:
        ref_words = normalize(r.reference).split()
        hyp_words = normalize(r.hypothesis if r.ok else "").split()
        total_errors += edits(ref_words, hyp_words)
        total_words += len(ref_words)
        ref_chars = normalize(r.reference).replace(" ", "")
        hyp_chars = normalize(r.hypothesis if r.ok else "").replace(" ", "")
        total_cerr += edits(list(ref_chars), list(hyp_chars))
        total_chars += len(ref_chars)
    lat = [r.latency_ms for r in good if r.latency_ms is not None]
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
        "wer_by_language": by_lang,
    }


def load_manifest(manifest: Path, data_dir: Path) -> list[tuple[dict, bytes]]:
    out = []
    for line in manifest.read_text().splitlines():
        if line.strip():
            record = json.loads(line)
            out.append((record, (data_dir / record["audio"]).read_bytes()))
    return out


def chunked_eval(
    manifest: Path, data_dir: Path, device: str, block_seconds: float = 2.0
) -> dict[str, Any]:
    """Prefix-decode proxy for block-chunked streaming (in-process)."""
    import numpy as np
    import torch
    from transformers import AutoModelForCTC, AutoProcessor
    from wavutil import read_wav, resample

    mid = "ibm-granite/granite-speech-5.0-470m-turboctc"
    processor = AutoProcessor.from_pretrained(mid)
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = AutoModelForCTC.from_pretrained(mid, dtype=dtype).to(device).eval()

    def decode(samples: np.ndarray) -> str:
        inputs = processor(samples, sampling_rate=16000, return_tensors="pt")
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
        with torch.inference_mode():
            logits = model(**inputs).logits
        return processor.batch_decode(logits.argmax(dim=-1))[0].strip()

    clips = load_manifest(manifest, data_dir)
    first_partials: list[float] = []
    total_errors = 0
    total_words = 0
    total_cerr = 0
    total_chars = 0
    for record, audio in clips:
        samples, rate, _ = read_wav(audio)
        samples = np.asarray(resample(samples, rate, 16000), dtype=np.float32)
        block = int(16000 * block_seconds)
        blocks = [samples[i : i + block] for i in range(0, len(samples), block)] or [
            samples
        ]
        t0 = time.perf_counter()
        first = decode(blocks[0])
        first_partials.append((time.perf_counter() - t0) * 1000)
        full = decode(samples)
        ref_words = normalize(record["reference"]).split()
        hyp_words = normalize(full).split()
        total_errors += edits(ref_words, hyp_words)
        total_words += len(ref_words)
        ref_chars = normalize(record["reference"]).replace(" ", "")
        hyp_chars = normalize(full).replace(" ", "")
        total_cerr += edits(list(ref_chars), list(hyp_chars))
        total_chars += len(ref_chars)
        print(
            f"[{record['id']}] first_partial={first_partials[-1]:.0f}ms "
            f"prefix_text={first[:60]!r} full_wer={edits(ref_words, hyp_words) / max(1, len(ref_words)):.2%}",
            flush=True,
        )

    return {
        "block_seconds": block_seconds,
        "clips": len(clips),
        "time_to_first_partial_p50_ms": percentile(first_partials, 50),
        "time_to_first_partial_p95_ms": percentile(first_partials, 95),
        "full_decode_overall_wer": total_errors / total_words if total_words else None,
        "full_decode_overall_cer": total_cerr / total_chars if total_chars else None,
    }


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
    parser.add_argument("--chunked", action="store_true")
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args(argv)

    if args.chunked:
        report = chunked_eval(
            args.manifest, args.data_dir or args.manifest.parent, args.device
        )
        print("\n" + json.dumps(report, indent=2))
        if args.json_out:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(json.dumps(report, indent=2))
            print(f"\nWrote {args.json_out}")
        return 0

    if not args.base_url:
        print("--base-url is required (unless --chunked)", file=sys.stderr)
        return 2
    data_dir = args.data_dir or args.manifest.parent
    clips = load_manifest(args.manifest, data_dir)
    print(f"loaded {len(clips)} clips", flush=True)
    levels = [int(x) for x in args.concurrency.split(",") if x.strip()]
    results, wall = asyncio.run(
        benchmark(args.base_url, clips, args.language, levels, args.timeout)
    )
    summary = summarise(results, wall)
    print("\n" + json.dumps(summary, indent=2))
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
