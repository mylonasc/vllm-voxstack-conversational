#!/usr/bin/env python3
"""Minimal batch transcription server around Nemotron streaming ASR (spike only).

Nemotron runs via Transformers with no official server. This wraps the
*streaming* generate path (``TextIteratorStreamer`` + chunked
``input_features`` generator) in the OpenAI ``POST /v1/audio/transcriptions``
contract that ``app/adapters/nemotron.py`` speaks, extended with an optional
``chunk_ms`` field (80/160/560/1120, default 560) selecting the cache-aware
operating point. The response carries ``{"text", "first_partial_ms"}`` —
the adapter reads ``text`` and ignores the rest.

Not for production: stdlib ``ThreadingHTTPServer``, no auth, one global
model instance. English only. Usage::

    python server.py --device cuda --port 8018
"""

from __future__ import annotations

import argparse
import cgi
import contextlib
import json
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

# chunk_ms -> num_lookahead_tokens (right context), from the Transformers docs.
CHUNKS = {80: 0, 160: 1, 560: 6, 1120: 13}


class Handler(BaseHTTPRequestHandler):
    server_version = "nemotron-spike/1"

    def log_message(self, *args: object) -> None:  # quiet
        pass

    def _send_json(self, code: int, payload: dict) -> None:
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/health":
            self._send_json(200, {"status": "ok"})
        else:
            self._send_json(404, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/v1/audio/transcriptions":
            self._send_json(404, {"error": "not found"})
            return
        try:
            form = cgi.FieldStorage(
                fp=self.rfile,
                headers=self.headers,
                environ={
                    "REQUEST_METHOD": "POST",
                    "CONTENT_TYPE": self.headers.get("Content-Type", ""),
                },
            )
        except Exception as exc:  # noqa: BLE001 - malformed body
            self._send_json(400, {"error": f"bad multipart body: {exc}"})
            return
        if "file" not in form:
            self._send_json(400, {"error": "missing file"})
            return
        payload = form["file"].file.read()
        chunk_ms = 560
        if "chunk_ms" in form:
            with contextlib.suppress(TypeError, ValueError):
                chunk_ms = int(form.getvalue("chunk_ms"))
        if chunk_ms not in CHUNKS:
            self._send_json(400, {"error": f"chunk_ms must be one of {sorted(CHUNKS)}"})
            return
        try:
            with self.server.lock:  # type: ignore[attr-defined]
                text, first_ms = self.server.transcribe(payload, chunk_ms)  # type: ignore[attr-defined]
        except Exception as exc:  # noqa: BLE001 - report inference failure
            self._send_json(500, {"error": f"{type(exc).__name__}: {exc}"})
            return
        self._send_json(200, {"text": text, "first_partial_ms": first_ms})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--port", type=int, default=8018)
    args = parser.parse_args(argv)

    from transformers import AutoModelForRNNT, AutoProcessor, TextIteratorStreamer
    from transformers.audio_utils import load_audio

    mid = "nvidia/nemotron-speech-streaming-en-0.6b"
    print(f"loading {mid} on {args.device} ...", flush=True)
    processor = AutoProcessor.from_pretrained(mid)
    model = AutoModelForRNNT.from_pretrained(mid, device_map=args.device).eval()
    print(
        f"supported latencies: {processor.supported_streaming_latencies_ms}", flush=True
    )

    sampling_rate = processor.feature_extractor.sampling_rate

    def transcribe(payload: bytes, chunk_ms: int) -> tuple[str, float | None]:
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
                    :, : processor.num_mel_frames_first_audio_chunk, :
                ]
                mel_idx = processor.num_mel_frames_first_audio_chunk
                hop = processor.feature_extractor.hop_length
                n_fft = processor.feature_extractor.n_fft
                start = mel_idx * hop - n_fft // 2
                while (
                    end := start + processor.num_samples_per_audio_chunk
                ) < audio.shape[0]:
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
                processor.tokenizer, skip_special_tokens=True
            )
            kwargs = {**first_inputs, "input_features": gen(), "streamer": streamer}
            started = time.perf_counter()
            first_ms: float | None = None
            thread = Thread(target=model.generate, kwargs=kwargs)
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

    server = ThreadingHTTPServer(("0.0.0.0", args.port), Handler)
    server.daemon_threads = True
    server.transcribe = transcribe  # type: ignore[attr-defined]
    # The Transformers streaming path keeps generate state on the model
    # object and is not safe under concurrent requests (lost wakeups /
    # hangs); serialize turns like the other spike servers.
    server.lock = threading.Lock()  # type: ignore[attr-defined]
    print(f"serving on :{args.port} (device={args.device})", flush=True)
    with contextlib.suppress(KeyboardInterrupt):
        server.serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
