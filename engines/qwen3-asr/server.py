#!/usr/bin/env python3
"""Qwen3-ASR batch STT on the EIFN-10 production harness.

Transformers AR decode via apply_transcription_request. Language map and
inference ported from spikes/005-qwen3-asr/server.py. Usage::

    python server.py --model-id Qwen/Qwen3-ASR-1.7B-hf --device cuda --port 8012
"""

from __future__ import annotations

import argparse
import io
import os
import sys
import tempfile
import wave
from pathlib import Path

for _p in (Path(__file__).resolve().parent, Path(__file__).resolve().parent.parent):
    sys.path.insert(0, str(_p))

from harness import EngineHarness, serve  # noqa: E402

LANGUAGES = {
    "chinese": "Chinese",
    "english": "English",
    "french": "French",
    "german": "German",
    "italian": "Italian",
    "japanese": "Japanese",
    "korean": "Korean",
    "portuguese": "Portuguese",
    "russian": "Russian",
    "spanish": "Spanish",
    "thai": "Thai",
    "vietnamese": "Vietnamese",
    "arabic": "Arabic",
    "turkish": "Turkish",
    "dutch": "Dutch",
    "en": "English",
    "de": "German",
    "es": "Spanish",
    "fr": "French",
    "it": "Italian",
    "pt": "Portuguese",
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id",
                        default=os.environ.get(
                            "QWEN_ASR_MODEL_ID", "Qwen/Qwen3-ASR-1.7B-hf"))
    parser.add_argument("--device", default=os.environ.get("QWEN_ASR_DEVICE", "cuda"),
                        choices=["cuda", "cpu"])
    parser.add_argument("--dtype", default=os.environ.get("QWEN_ASR_DTYPE", "bfloat16"),
                        choices=["bfloat16", "float16", "float32"])
    parser.add_argument("--port", type=int,
                        default=int(os.environ.get("QWEN_ASR_PORT", "8012")))
    args = parser.parse_args(argv)

    import torch
    from transformers import AutoModelForMultimodalLM, AutoProcessor

    dtypes = {"bfloat16": torch.bfloat16, "float16": torch.float16,
              "float32": torch.float32}
    dtype = dtypes[args.dtype]
    print(f"loading {args.model_id} on {args.device} ({args.dtype}) ...", flush=True)
    processor = AutoProcessor.from_pretrained(args.model_id)
    model = AutoModelForMultimodalLM.from_pretrained(
        args.model_id, dtype=dtype, device_map=args.device
    ).eval()

    def transcribe(payload: bytes, *, language: str | None, prompt: str | None,
                   response_format: str, extras: dict) -> dict:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp.write(payload)
            path = tmp.name
        try:
            lang = LANGUAGES.get((language or "").strip().lower(), language) or None
            kwargs: dict = {"audio": path}
            if lang:
                kwargs["language"] = lang
            if prompt:
                kwargs["prompt"] = prompt
            inputs = processor.apply_transcription_request(**kwargs)
            inputs = inputs.to(model.device, model.dtype)
            with torch.inference_mode():
                output_ids = model.generate(**inputs, max_new_tokens=256)
            generated = output_ids[:, inputs["input_ids"].shape[1]:]
            out = processor.decode(generated, return_format="transcription_only")
            text = out[0] if isinstance(out, list) else out
            return {"text": str(text).strip(), "language": language}
        finally:
            Path(path).unlink(missing_ok=True)

    def warm() -> dict:
        return transcribe(_silent_wav(), language="en", prompt=None,
                          response_format="json", extras={})

    import json

    record = json.loads((Path(__file__).parent / "capability.json").read_text())
    record["id"] = args.model_id
    record["provenance"]["model"] = args.model_id
    harness = EngineHarness(
        record=record,
        warm_fn=warm,
        stt_handler=transcribe,
        api_key=os.environ.get("ENGINE_API_KEY"),
    )
    serve(harness.create_app(), port=args.port)
    return 0


def _silent_wav(seconds: float = 1.0, rate: int = 16000) -> bytes:
    """Valid silent WAV for warmup (raw dummies fail RIFF parsing)."""
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(b"\x00" * (int(seconds * rate) * 2))
    return buffer.getvalue()


if __name__ == "__main__":
    sys.exit(main())
