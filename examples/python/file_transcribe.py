#!/usr/bin/env python3
"""Transcribe an audio or video file through the VoxStack batch endpoint.

    pip install httpx
    python examples/python/file_transcribe.py recording.mp3 \
        --url http://localhost:8100

Any format supported by ffmpeg works.  Raw PCM16LE mono 16 kHz files can be sent
with ``--raw`` (or simply use a ``.pcm`` extension).
"""

from __future__ import annotations

import argparse
import mimetypes
import sys
from pathlib import Path

import httpx


def content_type_for(path: Path, raw: bool) -> str:
    if raw or path.suffix.lower() in {".pcm", ".raw", ".s16le"}:
        return "audio/pcm"
    guessed, _ = mimetypes.guess_type(path.name)
    return guessed or "application/octet-stream"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    parser.add_argument("--url", default="http://localhost:8100")
    parser.add_argument(
        "--model",
        default="mistralai/Voxtral-Mini-4B-Realtime-2602",
    )
    parser.add_argument("--api-key", default=None, help="SERVICE_API_KEY, if set")
    parser.add_argument("--language", default=None, help="Optional ISO-639-1 code")
    parser.add_argument("--prompt", default=None, help="Optional vocabulary hint")
    parser.add_argument(
        "--format",
        dest="response_format",
        default="verbose_json",
        choices=["json", "text", "verbose_json"],
    )
    parser.add_argument("--raw", action="store_true", help="Treat input as raw PCM16LE")
    parser.add_argument("--timeout", type=float, default=900.0)
    args = parser.parse_args()

    if not args.file.exists():
        print(f"File not found: {args.file}", file=sys.stderr)
        return 2

    endpoint = args.url.rstrip("/") + "/v1/audio/transcriptions"
    headers = (
        {"Authorization": f"Bearer {args.api_key}"} if args.api_key else {}
    )

    data: dict[str, str] = {
        "model": args.model,
        "response_format": args.response_format,
    }
    if args.language:
        data["language"] = args.language
    if args.prompt:
        data["prompt"] = args.prompt

    with args.file.open("rb") as handle:
        files = {
            "file": (
                args.file.name,
                handle,
                content_type_for(args.file, args.raw),
            )
        }
        print(f"Uploading {args.file} ...", file=sys.stderr)
        response = httpx.post(
            endpoint,
            headers=headers,
            files=files,
            data=data,
            timeout=args.timeout,
        )

    if response.status_code != 200:
        print(
            f"HTTP {response.status_code}: {response.text}",
            file=sys.stderr,
        )
        return 1

    if args.response_format == "text":
        print(response.text)
    elif args.response_format == "json":
        print(response.json().get("text", ""))
    else:
        body = response.json()
        print(body.get("text", ""))
        print(
            f"\n[duration={body.get('duration')}s "
            f"language={body.get('language')} model={body.get('model')}]",
            file=sys.stderr,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
