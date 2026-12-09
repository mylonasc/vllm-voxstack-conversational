#!/usr/bin/env python3
"""Synthesize speech through the VoxStack TTS endpoint.

Requires a Qwen3-TTS CustomVoice model to be loaded (see MODEL in .env):

    python examples/python/tts_synthesize.py "Hello from VoxStack." \
        --url http://localhost:8100 --voice ryan --output speech.wav
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import httpx


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text", help="Text to synthesize")
    parser.add_argument("--url", default="http://localhost:8100")
    parser.add_argument(
        "--model",
        default=None,
        help="TTS model id; defaults to the model the gateway serves",
    )
    parser.add_argument("--voice", default="ryan", help="CustomVoice speaker name")
    parser.add_argument("--language", default=None, help="Optional language code")
    parser.add_argument("--output", default="speech.wav", type=Path)
    parser.add_argument("--api-key", default=None, help="SERVICE_API_KEY, if set")
    parser.add_argument("--timeout", type=float, default=300.0)
    args = parser.parse_args()

    body: dict[str, object] = {"input": args.text, "voice": args.voice}
    if args.model:
        body["model"] = args.model
    if args.language:
        body["language"] = args.language

    headers = {"Authorization": f"Bearer {args.api_key}"} if args.api_key else {}
    endpoint = args.url.rstrip("/") + "/v1/audio/speech"
    response = httpx.post(endpoint, headers=headers, json=body, timeout=args.timeout)

    if response.status_code != 200:
        print(
            f"HTTP {response.status_code}: {response.text[:500]}",
            file=sys.stderr,
        )
        return 1

    args.output.write_bytes(response.content)
    print(f"Wrote {len(response.content)} bytes to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
