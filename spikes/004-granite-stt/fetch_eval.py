#!/usr/bin/env python3
"""Fetch the Granite eval set (spike 004).

Reuses the FLEURS en/de clips from spike 002 when present and downloads the
Japanese (ja_jp) validation split for Granite's 7-language coverage. Writes
``data/manifest.jsonl`` consumed by ``bench_granite.py``. Audio stays
git-ignored (``spikes/*/data/``).
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from wavutil import duration_seconds, join_wav  # noqa: E402

FLEURS_URL = (
    "https://huggingface.co/datasets/google/fleurs/resolve/main/"
    "parquet-data/{lang}/{split}-00000-of-00001.parquet"
)
LANG_CODES = {"en_us": "en", "de_de": "de", "ja_jp": "ja"}
SPIKE002 = HERE.parent / "002-cohere-transcribe-stt" / "data"


def download(url: str, dest: Path) -> Path:
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading {url}", flush=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url) as response, tmp.open("wb") as handle:
        while chunk := response.read(1 << 20):
            handle.write(chunk)
    tmp.replace(dest)
    return dest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="validation")
    parser.add_argument("--per-language", type=int, default=12)
    parser.add_argument("--long-parts", type=int, default=3)
    parser.add_argument("--long-clips", type=int, default=2)
    parser.add_argument("--out", type=Path, default=HERE / "data")
    args = parser.parse_args(argv)

    try:
        import pyarrow.parquet as pq
    except ImportError:
        print("pyarrow is required", file=sys.stderr)
        return 2

    out: Path = args.out
    audio_dir = out / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []

    for locale, code in LANG_CODES.items():
        lang_dir = audio_dir / locale
        clips: list[tuple[bytes, str]] = []
        if locale in {"en_us", "de_de"} and (SPIKE002 / "manifest.jsonl").exists():
            for line in (SPIKE002 / "manifest.jsonl").read_text().splitlines():
                if not line.strip():
                    continue
                record = json.loads(line)
                if not record["id"].startswith(locale + "-"):
                    continue
                src = SPIKE002 / record["audio"]
                dest = lang_dir / Path(record["audio"]).name
                dest.parent.mkdir(parents=True, exist_ok=True)
                if not dest.exists():
                    dest.write_bytes(src.read_bytes())
                record["audio"] = str(dest.relative_to(out))
                records.append(record)
                if record["style"] == "short":
                    clips.append((dest.read_bytes(), record["reference"]))
            print(f"{locale}: reused {len(clips)} clips from spike 002", flush=True)
            continue
        parquet = download(
            FLEURS_URL.format(lang=locale, split=args.split),
            out / "parquet" / f"{locale}.parquet",
        )
        table = pq.read_table(parquet)
        rows = table.to_pylist()[: args.per_language]
        lang_dir.mkdir(parents=True, exist_ok=True)
        for index, row in enumerate(rows):
            payload = row["audio"]["bytes"]
            reference = row["raw_transcription"] or row["transcription"]
            if not payload or not reference:
                continue
            path = lang_dir / f"{index:03d}.wav"
            path.write_bytes(payload)
            duration = duration_seconds(payload)
            clips.append((payload, reference))
            records.append(
                {
                    "id": f"{locale}-{index:03d}",
                    "audio": str(path.relative_to(out)),
                    "language": code,
                    "reference": reference,
                    "duration_seconds": round(duration, 3),
                    "style": "short",
                }
            )
        for group in range(args.long_clips):
            selected = clips[group * args.long_parts : (group + 1) * args.long_parts]
            if len(selected) < args.long_parts:
                break
            combined = join_wav([p for p, _ in selected])
            path = lang_dir / f"long-{group:03d}.wav"
            path.write_bytes(combined)
            records.append(
                {
                    "id": f"{locale}-long-{group:03d}",
                    "audio": str(path.relative_to(out)),
                    "language": code,
                    "reference": " ".join(r for _, r in selected),
                    "duration_seconds": round(duration_seconds(combined), 3),
                    "style": "long",
                }
            )
        print(f"{locale}: {len(rows)} clips", flush=True)

    manifest = out / "manifest.jsonl"
    with manifest.open("w") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    total = sum(float(r["duration_seconds"]) for r in records)
    print(f"wrote {len(records)} clips ({total:.1f}s audio) to {manifest}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
