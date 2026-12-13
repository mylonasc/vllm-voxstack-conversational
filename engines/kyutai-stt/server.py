#!/usr/bin/env python3
"""Kyutai delayed-streams STT on the EIFN-10 production harness.

Batch path over the OpenAI transcriptions contract; the weights are
streaming-native (Mimi codec + Moshi-style delayed text stream) but the
server exposes buffered turns first — realtime sessions stay undeclared
until an EIFN-03 parity run proves them. Transformers inference via
kyutai/stt-1b-en_fr-trfs (1B, EN+FR, 0.5s delay) or kyutai/stt-2.6b-en-trfs
(2.6B, EN-only, 2.5s delay) as an accuracy anchor. Usage::

    python server.py --model-id kyutai/stt-1b-en_fr-trfs --device cuda --port 8022
    python server.py --model-id kyutai/stt-1b-en_fr-trfs --device cpu --dtype float32 --port 8022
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

MODEL_ID = "kyutai/stt-1b-en_fr-trfs"
# Gateway convention is 16 kHz PCM; Kyutai is natively 24 kHz.
GATEWAY_RATE = 16000
NATIVE_RATE = 24000


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id",
                        default=os.environ.get("KYUTAI_MODEL_ID", MODEL_ID))
    parser.add_argument("--device", default=os.environ.get("KYUTAI_DEVICE", "cuda"),
                        choices=["cuda", "cpu"])
    parser.add_argument("--dtype", default=os.environ.get("KYUTAI_DTYPE", "bfloat16"),
                        choices=["bfloat16", "float16", "float32"])
    parser.add_argument("--port", type=int,
                        default=int(os.environ.get("KYUTAI_PORT", "8022")))
    args = parser.parse_args(argv)

    import numpy as np
    import torch
    from transformers import (
        KyutaiSpeechToTextForConditionalGeneration,
        KyutaiSpeechToTextProcessor,
    )

    dtypes = {"bfloat16": torch.bfloat16, "float16": torch.float16,
              "float32": torch.float32}
    dtype = dtypes[args.dtype]
    print(f"loading {args.model_id} on {args.device} ({args.dtype}) ...", flush=True)
    processor = KyutaiSpeechToTextProcessor.from_pretrained(args.model_id)
    model = KyutaiSpeechToTextForConditionalGeneration.from_pretrained(
        args.model_id, dtype=dtype, device_map=args.device
    ).eval()

    def _to_24k_mono(payload: bytes) -> np.ndarray:
        import librosa
        import soundfile as sf

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp.write(payload)
            path = tmp.name
        try:
            audio, rate = sf.read(path, dtype="float32", always_2d=True)
        finally:
            Path(path).unlink(missing_ok=True)
        mono = audio.mean(axis=1)
        if rate != NATIVE_RATE:
            mono = librosa.resample(mono, orig_sr=rate, target_sr=NATIVE_RATE)
        return np.asarray(mono, dtype=np.float32)

    def transcribe(payload: bytes, *, language: str | None, prompt: str | None,
                   response_format: str, extras: dict) -> dict:
        del prompt, response_format, extras  # batch contract: text only
        mono24k = _to_24k_mono(payload)
        inputs = processor(audio=mono24k, sampling_rate=NATIVE_RATE,
                           return_tensors="pt")
        inputs = inputs.to(model.device)
        with torch.inference_mode():
            output_ids = model.generate(**inputs)
        text = processor.batch_decode(output_ids,
                                      skip_special_tokens=True)[0].strip()
        return {"text": text, "language": language}

    def warm() -> dict:
        return transcribe(_silent_wav(), language="en", prompt=None,
                          response_format="json", extras={})

    import json

    record = json.loads((Path(__file__).parent / "capability.json").read_text())
    record["id"] = f"kyutai/{args.model_id}"
    record["provenance"]["model"] = args.model_id
    harness = EngineHarness(
        record=record,
        warm_fn=warm,
        stt_handler=transcribe,
        api_key=os.environ.get("ENGINE_API_KEY"),
    )
    serve(harness.create_app(), port=args.port)
    return 0


def _silent_wav(seconds: float = 1.0, rate: int = GATEWAY_RATE) -> bytes:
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
