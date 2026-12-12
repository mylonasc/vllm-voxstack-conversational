#!/usr/bin/env python3
"""Nemotron streaming ASR on the EIFN-10 production harness.

Cache-aware streaming inference (chunk_ms operating point) behind the batch
transcriptions contract. The Transformers streaming path keeps generate
state on the model object: the harness lane serializes turns. Usage::

    python server.py --device cuda --port 8018
"""

from __future__ import annotations

import argparse
import io
import os
import sys
import tempfile
import threading
import time
import wave
from pathlib import Path

for _p in (Path(__file__).resolve().parent, Path(__file__).resolve().parent.parent):
    sys.path.insert(0, str(_p))

from harness import EngineHarness, HarnessError, serve  # noqa: E402

CHUNKS = {80: 0, 160: 1, 560: 6, 1120: 13}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default=os.environ.get("NEMOTRON_DEVICE", "cuda"),
                        choices=["cuda", "cpu"])
    parser.add_argument("--port", type=int,
                        default=int(os.environ.get("NEMOTRON_PORT", "8018")))
    args = parser.parse_args(argv)

    from transformers import AutoModelForRNNT, AutoProcessor, TextIteratorStreamer
    from transformers.audio_utils import load_audio

    mid = "nvidia/nemotron-speech-streaming-en-0.6b"
    print(f"loading {mid} on {args.device} ...", flush=True)
    processor = AutoProcessor.from_pretrained(mid)
    model = AutoModelForRNNT.from_pretrained(mid, device_map=args.device).eval()
    print(f"supported latencies: {processor.supported_streaming_latencies_ms}",
          flush=True)
    sampling_rate = processor.feature_extractor.sampling_rate

    def generate(payload: bytes, chunk_ms: int) -> tuple[str, float | None]:
        lookahead = CHUNKS[chunk_ms]
        processor.set_num_lookahead_tokens(lookahead)
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp.write(payload)
            path = tmp.name
        try:
            audio = load_audio(path, sampling_rate=sampling_rate)
            first_inputs = processor(
                audio[: processor.num_samples_first_audio_chunk],
                sampling_rate=sampling_rate,
                is_streaming=True,
                is_first_audio_chunk=True,
                return_tensors="pt",
            )
            first_inputs = first_inputs.to(model.device)

            def gen():
                yield first_inputs.input_features[
                    :, : processor.num_mel_frames_first_audio_chunk, :]
                mel_idx = processor.num_mel_frames_first_audio_chunk
                hop = processor.feature_extractor.hop_length
                n_fft = processor.feature_extractor.n_fft
                start = mel_idx * hop - n_fft // 2
                while (end := start + processor.num_samples_per_audio_chunk) < audio.shape[0]:
                    chunk = processor(
                        audio[start:end],
                        sampling_rate=sampling_rate,
                        is_streaming=True,
                        is_first_audio_chunk=False,
                        return_tensors="pt",
                    )
                    chunk = chunk.to(model.device)
                    yield chunk.input_features
                    mel_idx += processor.num_mel_frames_per_audio_chunk
                    start = mel_idx * hop - n_fft // 2

            streamer = TextIteratorStreamer(
                processor.tokenizer, skip_special_tokens=True)
            kwargs = {**first_inputs, "input_features": gen(), "streamer": streamer}
            started = time.perf_counter()
            first_ms: float | None = None
            thread = threading.Thread(target=model.generate, kwargs=kwargs)
            thread.start()
            pieces: list[str] = []
            for piece in streamer:
                if first_ms is None:
                    first_ms = (time.perf_counter() - started) * 1000
                pieces.append(piece)
            thread.join()
            return "".join(pieces), first_ms
        finally:
            Path(path).unlink(missing_ok=True)

    def transcribe(payload: bytes, *, language: str | None, prompt: str | None,
                   response_format: str, extras: dict) -> dict:
        try:
            chunk_ms = int(extras.get("chunk_ms", 560))
        except (TypeError, ValueError) as exc:
            raise HarnessError("chunk_ms must be an integer",
                               code="bad_audio", status=400) from exc
        if chunk_ms not in CHUNKS:
            raise HarnessError(f"chunk_ms must be one of {sorted(CHUNKS)}",
                               code="bad_audio", status=400)
        text, first_ms = generate(payload, chunk_ms)
        return {"text": text, "first_partial_ms": first_ms}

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
