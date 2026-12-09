#!/usr/bin/env python3
"""Minimal OpenAI-compatible SSE server around Libra-TTS (spike only).

Libra-TTS ships as a Python library with no server of its own; this wraps
``LibraTTS.synthesize`` in the contract ``app/adapters/libra.py`` speaks so
the gateway integration can be benchmarked end to end:

``POST /v1/audio/speech`` with ``{"model", "input", "voice", "language",
"style", "response_format", "stream"}`` emits SSE
``data: {"audio": "<base64 pcm16 mono>", "sample_rate": <hz>}`` frames and a
terminal ``data: [DONE]`` (or a WAV body when ``stream`` is false).

Not for production: stdlib ``ThreadingHTTPServer``, no auth, one global
model instance.  Usage::

    python server.py --backend cuda --port 8005
    python server.py --backend onnx --port 8006
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import struct
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

SAMPLE_RATE = 24000
FRAME_SAMPLES = 6000  # 0.25 s slices


def to_pcm16(audio) -> bytes:
    import numpy as np

    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    clipped = max(-1.0, min(1.0, float(np.max(np.abs(arr))))) if arr.size else 0.0
    _ = clipped
    ints = np.clip(arr * 32767.0, -32768, 32767).astype(np.int16)
    return ints.tobytes()


def wav_body(pcm: bytes, rate: int = SAMPLE_RATE) -> bytes:
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF", 36 + len(pcm), b"WAVE", b"fmt ", 16, 1, 1,
        rate, rate * 2, 2, 16, b"data", len(pcm),
    )
    return header + pcm


class Handler(BaseHTTPRequestHandler):
    server_version = "libra-spike/1"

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
        if self.path != "/v1/audio/speech":
            self._send_json(404, {"error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length) or b"{}")
        except (ValueError, OSError):
            self._send_json(400, {"error": "invalid JSON"})
            return
        text = str(payload.get("input", ""))
        voice = str(payload.get("voice", "nina"))
        language = payload.get("language") or "auto"
        style = payload.get("style")
        if not text:
            self._send_json(400, {"error": "missing input"})
            return
        tts = self.server.tts  # type: ignore[attr-defined]
        lock = self.server.synth_lock  # type: ignore[attr-defined]
        try:
            started = time.perf_counter()
            with lock:
                audio = tts.synthesize(text, voice=voice, lang=language, style=style)
            synth_ms = (time.perf_counter() - started) * 1000
            pcm = to_pcm16(audio)
        except Exception as exc:  # noqa: BLE001 - report synthesis failure
            self._send_json(500, {"error": f"{type(exc).__name__}: {exc}"})
            return
        print(
            f"synth voice={voice} lang={language} chars={len(text)} "
            f"audio={len(pcm) / 2 / SAMPLE_RATE:.2f}s synth_ms={synth_ms:.0f}",
            file=sys.stderr, flush=True,
        )
        if not payload.get("stream", True):
            body = wav_body(pcm)
            self.send_response(200)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Synth-Ms", f"{synth_ms:.0f}")
        self.end_headers()
        try:
            for offset in range(0, len(pcm), FRAME_SAMPLES * 2):
                frame = {
                    "audio": base64.b64encode(pcm[offset : offset + FRAME_SAMPLES * 2]).decode(),
                    "sample_rate": SAMPLE_RATE,
                }
                self.wfile.write(f"data: {json.dumps(frame)}\n\n".encode())
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", default="cuda", choices=["cuda", "onnx", "auto"])
    parser.add_argument("--port", type=int, default=8005)
    parser.add_argument("--model", default=None)
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--no-compile", action="store_true",
                        help="disable CUDA graphs (slower, but thread-safe for concurrent requests)")
    args = parser.parse_args(argv)

    from libra_tts import LibraTTS

    print(f"loading Libra-TTS backend={args.backend} ...", flush=True)
    tts = LibraTTS(model=args.model, backend=args.backend, threads=args.threads,
                   compile=False if args.no_compile else None)
    print("voices:", tts.voices, "sample test ...", flush=True)

    server = ThreadingHTTPServer(("0.0.0.0", args.port), Handler)
    server.daemon_threads = True
    server.tts = tts  # type: ignore[attr-defined]
    # Stock LibraTTS captures CUDA graphs, which is not thread-safe: concurrent
    # synthesize() calls fail with stream-capture errors (see results/libra-cuda.json).
    # Serialize synthesis; throughput then scales via process replicas, not threads.
    server.synth_lock = threading.Lock()  # type: ignore[attr-defined]
    print(f"serving on :{args.port} (backend={args.backend})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
