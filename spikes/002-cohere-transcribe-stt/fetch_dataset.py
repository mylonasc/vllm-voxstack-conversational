#!/usr/bin/env python3
"""Build a small, reproducible ASR evaluation set from FLEURS.

Downloads the FLEURS validation parquet for the requested languages, extracts a
handful of clips per language and writes a JSONL manifest that ``bench_stt.py``
consumes.  Short clips are kept individually; groups of ``--long-parts`` clips
are also concatenated (with 0.5 s of silence) into long-form recordings so the
benchmark exercises the model's >35 s chunking path.

The audio never lands in git (``benchmarks/stt/data/`` is ignored); only this
script, the manifest schema and the result JSON are committed.

Example::

    python benchmarks/stt/fetch_dataset.py --languages en_us,de_de,el_gr
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

_HERE_PARENT = Path(__file__).resolve().parent
if str(_HERE_PARENT) not in sys.path:
    sys.path.insert(0, str(_HERE_PARENT))

from wavutil import duration_seconds, join_wav

FLEURS_URL = (
    "https://huggingface.co/datasets/google/fleurs/resolve/main/"
    "parquet-data/{lang}/{split}-00000-of-00001.parquet"
)

# FLEURS locale -> (Cohere/ISO-639-1 language code, script for CER).
LANG_CODES = {
    "en_us": "en",
    "de_de": "de",
    "el_gr": "el",
    "es_419": "es",
    "fr_fr": "fr",
    "it_it": "it",
    "pt_br": "pt",
}

HERE = Path(__file__).resolve().parent


def download(url: str, dest: Path, *, force: bool = False) -> Path:
    if dest.exists() and not force:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading {url}", file=sys.stderr, flush=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url) as response, tmp.open("wb") as handle:
        while chunk := response.read(1 << 20):
            handle.write(chunk)
    tmp.replace(dest)
    return dest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--languages",
        default="en_us,de_de,el_gr",
        help="comma-separated FLEURS locales (default en_us,de_de,el_gr)",
    )
    parser.add_argument("--split", default="validation")
    parser.add_argument(
        "--per-language",
        type=int,
        default=12,
        help="short clips to extract per language (default 12)",
    )
    parser.add_argument(
        "--long-parts",
        type=int,
        default=3,
        help="clips per long-form recording; 0 disables long-form (default 3)",
    )
    parser.add_argument(
        "--long-clips",
        type=int,
        default=2,
        help="long-form recordings per language (default 2)",
    )
    parser.add_argument("--out", type=Path, default=HERE / "data")
    parser.add_argument("--force-download", action="store_true")
    args = parser.parse_args(argv)

    try:
        import pyarrow.parquet as pq
    except ImportError:
        print(
            "pyarrow is required: pip install -r benchmarks/stt/requirements.txt",
            file=sys.stderr,
        )
        return 2

    out: Path = args.out
    audio_dir = out / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    parquet_dir = out / "parquet"
    records: list[dict[str, object]] = []

    for locale in [item.strip() for item in args.languages.split(",") if item.strip()]:
        if locale not in LANG_CODES:
            print(f"warning: unknown locale {locale!r}, skipping", file=sys.stderr)
            continue
        language = LANG_CODES[locale]
        parquet = download(
            FLEURS_URL.format(lang=locale, split=args.split),
            parquet_dir / f"{locale}.parquet",
            force=args.force_download,
        )
        table = pq.read_table(parquet)
        rows = table.to_pylist()[: args.per_language]
        lang_dir = audio_dir / locale
        lang_dir.mkdir(parents=True, exist_ok=True)

        clips: list[tuple[bytes, str]] = []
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
                    "language": language,
                    "reference": reference,
                    "duration_seconds": round(duration, 3),
                    "style": "short",
                }
            )

        if args.long_parts > 1:
            for group in range(args.long_clips):
                start = group * args.long_parts
                selected = clips[start : start + args.long_parts]
                if len(selected) < args.long_parts:
                    break
                combined = join_wav([payload for payload, _ in selected])
                path = lang_dir / f"long-{group:03d}.wav"
                path.write_bytes(combined)
                duration = duration_seconds(combined)
                records.append(
                    {
                        "id": f"{locale}-long-{group:03d}",
                        "audio": str(path.relative_to(out)),
                        "language": language,
                        "reference": " ".join(ref for _, ref in selected),
                        "duration_seconds": round(duration, 3),
                        "style": "long",
                    }
                )
        print(
            f"{locale}: {len(rows)} clips, long={args.long_clips}x{args.long_parts}",
            file=sys.stderr,
        )

    manifest = out / "manifest.jsonl"
    with manifest.open("w") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    total_audio = sum(float(r["duration_seconds"]) for r in records)
    print(
        f"wrote {len(records)} clips ({total_audio:.1f}s audio) to {manifest}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
