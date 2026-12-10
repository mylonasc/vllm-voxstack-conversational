#!/usr/bin/env python3
"""Libra-TTS on the EIFN-10 production harness.

Python library (CUDA graphs / ONNX) behind the contract endpoint. Inference
ported from spikes/003-libra-tts/server.py; whole-utterance synthesis is
sliced for delivery. Usage::

    python server.py --backend cuda --threads 16 --port 8005
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

for _p in (Path(__file__).resolve().parent, Path(__file__).resolve().parent.parent):
    sys.path.insert(0, str(_p))

from harness import EngineHarness, serve  # noqa: E402

SAMPLE_RATE = 24000
FRAME_SAMPLES = 6000  # 0.25 s slices


def to_pcm16(audio) -> bytes:
    import numpy as np

    try:
        import torch

        if torch.is_tensor(audio):
            audio = audio.detach().cpu()
    except ImportError:
        pass
    arr = np.asarray(audio).reshape(-1).astype(np.float32)
    ints = (arr.clip(-1.0, 1.0) * 32767.0).astype("<i2")
    return ints.tobytes()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", default=os.environ.get("LIBRA_BACKEND", "cuda"),
                        choices=["cuda", "onnx", "auto"])
    parser.add_argument("--threads", type=int,
                        default=int(os.environ.get("LIBRA_THREADS", "16")))
    parser.add_argument("--model", default=os.environ.get("LIBRA_MODEL"))
    parser.add_argument("--port", type=int,
                        default=int(os.environ.get("LIBRA_PORT", "8005")))
    parser.add_argument("--no-compile", action="store_true")
    args = parser.parse_args(argv)

    from libra_tts import LibraTTS

    print(f"loading libra-tts (backend={args.backend}) ...", flush=True)
    tts = LibraTTS(model=args.model, backend=args.backend, threads=args.threads,
                   compile=False if args.no_compile else None)
    print("libra-tts ready", flush=True)

    def synthesize(text: str, *, voice: str, language: str | None,
                   style: str | None, extras: dict):
        audio = tts.synthesize(text, voice=voice, lang=language, style=style)
        pcm = to_pcm16(audio)
        for offset in range(0, len(pcm), FRAME_SAMPLES * 2):
            yield pcm[offset:offset + FRAME_SAMPLES * 2], SAMPLE_RATE

    def warm() -> None:
        for _ in synthesize("warmup", voice="nina", language=None,
                            style=None, extras={}):
            pass

    import json

    record = json.loads((Path(__file__).parent / "capability.json").read_text())
    harness = EngineHarness(
        record=record,
        warm_fn=warm,
        tts_handler=synthesize,
        api_key=os.environ.get("ENGINE_API_KEY"),
    )
    serve(harness.create_app(), port=args.port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
