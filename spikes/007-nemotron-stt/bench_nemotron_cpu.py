#!/usr/bin/env python3
"""Benchmark the Nemotron q8_0 GGUF on CPU via crispasr (spike 007).

Runs the English FLEURS clips (spike 002 set) through
``crispasr.Session(path, backend="nemotron")`` sequentially, reporting
WER, latency and RTF. Auto-detection fails on this GGUF's architecture tag,
so the backend is pinned explicitly.
"""

from __future__ import annotations

import json
import re
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from wavutil import read_wav, resample  # noqa: E402


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s']", " ", text.lower())).strip()


def wer(reference: str, hypothesis: str) -> float:
    ref, hyp = normalize(reference).split(), normalize(hypothesis).split()
    if not ref:
        return 0.0 if not hyp else 1.0
    prev = list(range(len(hyp) + 1))
    for i, rc in enumerate(ref, 1):
        cur = [i]
        for j, hc in enumerate(hyp, 1):
            cost = 0 if rc == hc else 1
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost))
        prev = cur
    return prev[-1] / len(ref)


def main(argv: list[str] | None = None) -> int:
    import argparse

    import crispasr
    import numpy as np

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("../002-cohere-transcribe-stt/data/manifest.jsonl"),
    )
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--gguf", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args(argv)

    data_dir = args.data_dir or args.manifest.parent
    records = [
        json.loads(line)
        for line in args.manifest.read_text().splitlines()
        if line.strip()
    ]
    records = [r for r in records if r.get("language") == "en"]
    print(f"loaded {len(records)} en clips", flush=True)

    session = crispasr.Session(
        str(args.gguf), backend="nemotron", n_threads=args.threads
    )
    print(f"backend: {session.backend}", flush=True)

    results = []
    for record in records:
        audio = (data_dir / record["audio"]).read_bytes()
        samples, rate, _ = read_wav(audio)
        pcm = np.asarray(resample(samples, rate, 16000), dtype=np.float32)
        start = time.perf_counter()
        try:
            segments = session.transcribe(pcm, language="en")
            hypothesis = " ".join(seg.text.strip() for seg in segments)
            ok: bool = True
            error = None
        except Exception as exc:  # noqa: BLE001
            hypothesis, ok, error = "", False, f"{type(exc).__name__}: {exc}"
        elapsed_ms = (time.perf_counter() - start) * 1000
        audio_seconds = len(pcm) / 16000
        results.append(
            {
                "id": record["id"],
                "ok": ok,
                "error": error,
                "latency_ms": elapsed_ms if ok else None,
                "audio_seconds": audio_seconds,
                "rtf": audio_seconds / (elapsed_ms / 1000) if ok else None,
                "hypothesis": hypothesis,
                "reference": record["reference"],
                "wer": wer(record["reference"], hypothesis) if ok else None,
            }
        )
        print(
            f"[{record['id']}] {'ok' if ok else 'FAIL ' + str(error)} "
            f"{elapsed_ms:.0f}ms WER={results[-1]['wer']:.2%}"
            if ok
            else "",
            flush=True,
        )
    session.close()

    good = [r for r in results if r["ok"]]
    lat = [r["latency_ms"] for r in good if r["latency_ms"] is not None]
    lat_sorted = sorted(lat)
    p50 = lat_sorted[len(lat_sorted) // 2] if lat_sorted else None
    errors = 0
    words = 0
    for r in good:
        ref = normalize(r["reference"]).split()
        hyp = normalize(r["hypothesis"]).split()
        prev = list(range(len(hyp) + 1))
        for i, rc in enumerate(ref, 1):
            cur = [i]
            for j, hc in enumerate(hyp, 1):
                cost = 0 if rc == hc else 1
                cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost))
            prev = cur
        errors += prev[-1]
        words += len(ref)
    summary = {
        "requests": len(results),
        "ok": len(good),
        "overall_wer": errors / words if words else None,
        "mean_wer": statistics.fmean([r["wer"] for r in good if r["wer"] is not None])
        if good
        else None,
        "latency_p50_ms": p50,
        "rtf": sum(r["rtf"] or 0 for r in good) / len(good) if good else 0,
    }
    print("\n" + json.dumps(summary, indent=2))
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps({"summary": summary, "requests": results}, indent=2)
        )
        print(f"\nWrote {args.json_out}")
    return 0 if summary["ok"] == summary["requests"] else 1


if __name__ == "__main__":
    sys.exit(main())
