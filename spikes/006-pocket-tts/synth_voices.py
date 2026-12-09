#!/usr/bin/env python3
"""Synthesize the fixed multilingual phrase set (spike 006, Pocket TTS).

Same 4 EN + 4 DE phrases as the other TTS spikes (see spikes/README.md).
Drives the spike SSE server, writes one wav per phrase to --out-dir.
Not a benchmark — sizes stay small for committed listening artifacts.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import sys
import wave
from pathlib import Path

import httpx

PHRASES: dict[str, dict[str, str]] = {
    "greeting": {
        "en": "Good evening! Your table for two is ready.",
        "de": "Guten Abend! Ihr Tisch für zwei ist bereit.",
    },
    "price": {
        "en": "The total is $42.50, due at half past six.",
        "de": "Der Gesamtbetrag ist 42,50 Euro, fällig um halb sieben.",
    },
    "nameday": {
        "en": "Doctor Müller will see you on Friday, March 14th.",
        "de": "Frau Doktor Müller empfängt Sie am Freitag, dem 14. März.",
    },
    "request": {
        "en": "Excuse me, could you speak a little more slowly, please?",
        "de": "Entschuldigen Sie, könnten Sie bitte etwas langsamer sprechen?",
    },
}


async def synth_one(
    client: httpx.AsyncClient, base_url: str, voice: str, language: str, text: str
) -> tuple[bytes, int]:
    payload = {
        "model": "pocket-tts",
        "input": text,
        "voice": voice,
        "language": language,
        "response_format": "pcm",
        "stream": True,
    }
    pcm = b""
    rate = 24000
    pending = b""
    async with client.stream(
        "POST",
        f"{base_url.rstrip('/')}/v1/audio/speech",
        json=payload,
        timeout=httpx.Timeout(600.0),
    ) as response:
        response.raise_for_status()
        async for chunk in response.aiter_bytes():
            pending += chunk
            while b"\n\n" in pending:
                frame, pending = pending.split(b"\n\n", 1)
                line = next(
                    (ln for ln in frame.splitlines() if ln.startswith(b"data:")),
                    None,
                )
                if line is None:
                    continue
                text_data = line[5:].strip()
                if text_data == b"[DONE]":
                    continue
                event = json.loads(text_data)
                if event.get("audio"):
                    pcm += base64.b64decode(event["audio"])
                    rate = int(event.get("sample_rate", rate))
    return pcm, rate


async def main_async(args: argparse.Namespace) -> None:
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    async with httpx.AsyncClient() as client:
        for pid, pair in PHRASES.items():
            for lang in ("en", "de"):
                if args.lang and lang != args.lang:
                    continue
                pcm, rate = await synth_one(
                    client, args.base_url, args.voice, lang, pair[lang]
                )
                path = out / f"{lang}-{pid}.wav"
                with wave.open(str(path), "wb") as fh:
                    fh.setnchannels(1)
                    fh.setsampwidth(2)
                    fh.setframerate(rate)
                    fh.writeframes(pcm)
                print(f"wrote {path} ({len(pcm) / 2 / rate:.1f}s)", flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--voice", default="alba")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--lang", default=None, choices=["en", "de"])
    args = parser.parse_args(argv)
    asyncio.run(main_async(args))
    return 0


if __name__ == "__main__":
    sys.exit(main())
