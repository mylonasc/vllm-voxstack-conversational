#!/usr/bin/env python3
"""Granite TurboCTC batch STT on the EIFN-10 production harness.

Greedy deterministic CTC decoding. No upstream server exists; inference is
ported from spikes/004-granite-stt/server.py (+wavutil.py). Usage::

    python server.py --device cuda --dtype float16 --port 8007
"""

from __future__ import annotations

import argparse
import io
import os
import sys
import wave
from pathlib import Path

for _p in (Path(__file__).resolve().parent, Path(__file__).resolve().parent.parent):
    sys.path.insert(0, str(_p))

from harness import EngineHarness, serve  # noqa: E402
from wavutil import read_wav, resample  # noqa: E402

MODEL_ID = "ibm-granite/granite-speech-5.0-470m-turboctc"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default=os.environ.get("GRANITE_DEVICE", "cuda"),
                        choices=["cuda", "cpu"])
    parser.add_argument("--dtype", default=os.environ.get("GRANITE_DTYPE", "float16"),
                        choices=["float16", "float32"])
    parser.add_argument("--port", type=int,
                        default=int(os.environ.get("GRANITE_PORT", "8007")))
    args = parser.parse_args(argv)

    import numpy as np
    import torch
    from transformers import AutoModelForCTC, AutoProcessor

    dtype = torch.float16 if args.dtype == "float16" else torch.float32
    print(f"loading {MODEL_ID} on {args.device} ({args.dtype}) ...", flush=True)
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = (
        AutoModelForCTC.from_pretrained(MODEL_ID, dtype=dtype).to(args.device).eval()
    )

    def transcribe(payload: bytes, *, language: str | None, prompt: str | None,
                   response_format: str, extras: dict) -> dict:
        samples, rate, _ = read_wav(payload)
        samples = resample(samples, rate, 16000)
        inputs = processor(
            np.asarray(samples, dtype=np.float32),
            sampling_rate=16000,
            return_tensors="pt",
        )
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
        with torch.inference_mode():
            logits = model(**inputs).logits
        ids = logits.argmax(dim=-1)
        text = processor.batch_decode(ids)[0].strip()
        return {"text": text}

    def warm() -> dict:
        return transcribe(_silent_wav(), language="en", prompt=None,
                          response_format="json", extras={})

    import json

    record = json.loads((Path(__file__).parent / "capability.json").read_text())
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
