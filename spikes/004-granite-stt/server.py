#!/usr/bin/env python3
"""Minimal batch transcription server around Granite TurboCTC (spike only).

Granite ships via Transformers with no official server. This wraps greedy
CTC decoding in the OpenAI ``POST /v1/audio/transcriptions`` contract that
``app/adapters/granite.py`` speaks: multipart ``file`` (+ ``model``,
``language``) → ``{"text": ...}``.

Not for production: stdlib ``ThreadingHTTPServer``, no auth, one global
model instance. Usage::

    python server.py --device cuda --port 8007
    python server.py --device cpu --port 8008
"""

from __future__ import annotations

import argparse
import cgi
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MODEL_ID = "ibm-granite/granite-speech-5.0-470m-turboctc"


class Handler(BaseHTTPRequestHandler):
    server_version = "granite-spike/1"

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
        try:
            text = self.server.transcribe(payload)  # type: ignore[attr-defined]
        except Exception as exc:  # noqa: BLE001 - report inference failure
            self._send_json(500, {"error": f"{type(exc).__name__}: {exc}"})
            return
        self._send_json(200, {"text": text})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--port", type=int, default=8007)
    parser.add_argument("--dtype", default="float16", choices=["float16", "float32"])
    args = parser.parse_args(argv)

    import numpy as np
    import torch
    from transformers import AutoModelForCTC, AutoProcessor
    from wavutil import read_wav, resample

    dtype = torch.float16 if args.dtype == "float16" else torch.float32
    print(f"loading {MODEL_ID} on {args.device} ({args.dtype}) ...", flush=True)
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = (
        AutoModelForCTC.from_pretrained(MODEL_ID, dtype=dtype).to(args.device).eval()
    )
    print(
        f"vram: {torch.cuda.memory_allocated() / 1e9:.2f} GB"
        if args.device == "cuda"
        else "cpu mode",
        flush=True,
    )

    def transcribe(payload: bytes) -> str:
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
        return processor.batch_decode(ids)[0].strip()

    # Warm-up happens on the first request (bench harness sends warmups).
    import contextlib

    server = ThreadingHTTPServer(("0.0.0.0", args.port), Handler)
    server.daemon_threads = True
    server.transcribe = transcribe  # type: ignore[attr-defined]
    print(f"serving on :{args.port} (device={args.device})", flush=True)
    with contextlib.suppress(KeyboardInterrupt):
        server.serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
