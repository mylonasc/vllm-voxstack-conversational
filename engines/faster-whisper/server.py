#!/usr/bin/env python3
"""faster-whisper batch STT on the EIFN-10 production harness.

Replaces the stdlib spike server with identical inference. Usage::

    python server.py --model-size tiny --device cpu --compute-type int8 --port 8019
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
import tempfile
import wave
from pathlib import Path

for _p in (Path(__file__).resolve().parent, Path(__file__).resolve().parent.parent):
    sys.path.insert(0, str(_p))

from harness import EngineHarness, HarnessError, serve  # noqa: E402


def _as_wav(payload: bytes) -> bytes:
    if payload[:4] == b"RIFF":
        return payload
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(payload)
    return buffer.getvalue()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-size",
                        default=os.environ.get("WHISPER_MODEL_SIZE", "base"))
    parser.add_argument("--device", default=os.environ.get("WHISPER_DEVICE", "cpu"))
    parser.add_argument("--compute-type",
                        default=os.environ.get("WHISPER_COMPUTE_TYPE", "int8"))
    parser.add_argument("--port", type=int,
                        default=int(os.environ.get("WHISPER_PORT", "8019")))
    args = parser.parse_args(argv)

    from faster_whisper import WhisperModel

    print(f"loading faster-whisper {args.model_size} ({args.device}) ...", flush=True)
    model = WhisperModel(
        args.model_size, device=args.device, compute_type=args.compute_type)

    def transcribe(payload: bytes, *, language: str | None, prompt: str | None,
                   response_format: str, extras: dict) -> dict:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp.write(_as_wav(payload))
            path = tmp.name
        try:
            try:
                segments, info = model.transcribe(
                    path,
                    language=language or None,
                    initial_prompt=prompt or None,
                    word_timestamps=(response_format == "verbose_json"),
                )
            except ValueError as exc:
                raise HarnessError(f"unsupported language: {language}",
                                   code="unsupported_language", status=400) from exc
            texts: list[str] = []
            words: list[dict] = []
            for segment in segments:
                texts.append(segment.text)
                if response_format == "verbose_json" and segment.words:
                    for word in segment.words:
                        words.append({"word": word.word, "start": word.start,
                                      "end": word.end})
            result: dict = {"text": "".join(texts).strip(),
                            "language": getattr(info, "language", None) or language}
            if response_format == "verbose_json":
                result["words"] = words
            return result
        finally:
            Path(path).unlink(missing_ok=True)

    def warm() -> dict:
        return transcribe(b"\x00\x01" * 8000, language=None, prompt=None,
                          response_format="json", extras={})

    record = json.loads((Path(__file__).parent / "capability.json").read_text())
    if args.model_size == "base":
        record["provenance"]["model"] = "Systran/faster-whisper-base"
    harness = EngineHarness(
        record=record,
        warm_fn=warm,
        stt_handler=transcribe,
        api_key=os.environ.get("ENGINE_API_KEY"),
    )
    serve(harness.create_app(), port=args.port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
