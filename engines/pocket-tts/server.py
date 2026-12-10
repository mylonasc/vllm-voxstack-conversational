#!/usr/bin/env python3
"""Pocket TTS on the EIFN-10 production harness.

Wraps TTSModel.generate_audio_stream in the contract SSE shape. The harness
lane serializes turns (the model is not thread-safe); voice states are cached
per reference. Usage::

    python server.py --language english --port 8016 [--device cuda]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
from pathlib import Path

for _p in (Path(__file__).resolve().parent, Path(__file__).resolve().parent.parent):
    sys.path.insert(0, str(_p))

from harness import EngineHarness, serve  # noqa: E402

SAMPLE_RATE = 24000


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
    parser.add_argument("--language", default=os.environ.get("POCKET_LANGUAGE", "english"))
    parser.add_argument("--port", type=int,
                        default=int(os.environ.get("POCKET_PORT", "8016")))
    parser.add_argument("--device", default=os.environ.get("POCKET_DEVICE", "cpu"),
                        choices=["cpu", "cuda"])
    args = parser.parse_args(argv)

    from pocket_tts import TTSModel

    print(f"loading pocket-tts ({args.language}, {args.device}) ...", flush=True)
    model = TTSModel.load_model(args.language)
    if args.device == "cuda":
        model.to("cuda")
    print("voices: alba (default) + audio-prompt cloning", flush=True)

    states: dict[str, object] = {}
    states_lock = threading.Lock()

    def voice_state(voice: str):
        with states_lock:
            if voice not in states:
                states[voice] = model.get_state_for_audio_prompt(voice)
            return states[voice]

    def synthesize(text: str, *, voice: str, language: str | None,
                   style: str | None, extras: dict):
        state = voice_state(voice)
        for piece in model.generate_audio_stream(state, text):
            yield to_pcm16(piece), SAMPLE_RATE

    def warm() -> None:
        for _ in synthesize("warmup", voice="alba", language=None,
                            style=None, extras={}):
            pass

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
