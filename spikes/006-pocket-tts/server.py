#!/usr/bin/env python3
"""Minimal OpenAI-compatible SSE server around Pocket TTS (spike only).

Pocket TTS ships a Python library and a demo web UI but no OpenAI-compatible
streaming server. This wraps ``TTSModel.generate_audio_stream`` in the SSE
contract that ``app/adapters/pocket.py`` speaks:

``POST /v1/audio/speech`` with ``{"model", "input", "voice", "language",
"response_format": "pcm", "stream": true}`` emits SSE
``data: {"audio": "<base64 pcm16 mono>", "sample_rate": <hz>}`` frames and a
terminal ``data: [DONE]`` (or a WAV body when ``stream`` is false).

``voice`` is a pre-made voice name or an ``hf://``/local audio-prompt path
for cloning. Voice states are cached; synthesis holds a process-wide lock
(the model is documented NOT thread-safe).

Not for production: stdlib ``ThreadingHTTPServer``, no auth, one global
model instance. Usage::

    python server.py --language english --port 8016
    python server.py --language english --port 8016 --device cuda  # optional GPU check
"""

from __future__ import annotations

import argparse
import base64
import json
import struct
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

SAMPLE_RATE = 24000
FRAME_SAMPLES = 4800  # 0.2 s slices for SSE delivery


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


class Handler(BaseHTTPRequestHandler):
    server_version = "pocket-spike/1"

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
        voice = str(payload.get("voice", "alba"))
        if not text:
            self._send_json(400, {"error": "missing input"})
            return
        if not payload.get("stream", True):
            self._send_json(400, {"error": "this spike server only streams (stream=true)"})
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        lock = self.server.lock  # type: ignore[attr-defined]
        started = time.perf_counter()
        first_ms: float | None = None
        total_pcm = 0
        try:
            with lock:
                state = self.server.voice_state(voice)  # type: ignore[attr-defined]
                stream = self.server.model.generate_audio_stream(state, text)  # type: ignore[attr-defined]
                for piece in stream:
                    pcm = to_pcm16(piece)
                    total_pcm += len(pcm)
                    if first_ms is None:
                        first_ms = (time.perf_counter() - started) * 1000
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
            return
        except Exception as exc:  # noqa: BLE001 - report synthesis failure
            print(f"synth error: {exc}", file=sys.stderr, flush=True)
            return
        synth_ms = (time.perf_counter() - started) * 1000
        print(f"synth voice={voice} chars={len(text)} audio={total_pcm / 2 / SAMPLE_RATE:.2f}s "
              f"first_chunk_ms={first_ms:.0f} total_ms={synth_ms:.0f}",
              file=sys.stderr, flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--language", default="english")
    parser.add_argument("--port", type=int, default=8016)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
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

    server = ThreadingHTTPServer(("0.0.0.0", args.port), Handler)
    server.daemon_threads = True
    server.model = model  # type: ignore[attr-defined]
    server.voice_state = voice_state  # type: ignore[attr-defined]
    server.lock = threading.Lock()  # type: ignore[attr-defined]
    print(f"serving on :{args.port} (device={args.device})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
