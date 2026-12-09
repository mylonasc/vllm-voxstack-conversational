#!/usr/bin/env python3
"""Minimal batch transcription server around Qwen3-ASR (spike only).

Qwen3-ASR runs via Transformers with no official server. This wraps
``apply_transcription_request`` + greedy ``generate`` in the OpenAI
``POST /v1/audio/transcriptions`` contract that ``app/adapters/qwen_asr.py``
speaks, extended with optional ``language`` (ISO code, mapped to Qwen language
names) and ``prompt`` (hotwords/context) multipart fields.

Not for production: stdlib ``ThreadingHTTPServer``, no auth, one global
model instance. Usage::

    python server.py --model-id /tmp/opencode/qwen-models/Qwen3-ASR-0.6B-hf \\
        --device cuda --port 8012
"""

from __future__ import annotations

import argparse
import cgi
import json
import sys
import tempfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

# ISO-639-1 -> Qwen language names (codes also work; names are explicit).
LANGUAGES = {
    "en": "English",
    "de": "German",
    "fr": "French",
    "es": "Spanish",
    "pt": "Portuguese",
    "it": "Italian",
    "ar": "Arabic",
    "zh": "Chinese",
    "ja": "Japanese",
    "ko": "Korean",
    "nl": "Dutch",
    "ru": "Russian",
}


class Handler(BaseHTTPRequestHandler):
    server_version = "qwen-asr-spike/1"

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
        language = form.getvalue("language") if "language" in form else None
        prompt = form.getvalue("prompt") if "prompt" in form else None
        try:
            text = self.server.transcribe(payload, language=language, prompt=prompt)  # type: ignore[attr-defined]
        except Exception as exc:  # noqa: BLE001 - report inference failure
            self._send_json(500, {"error": f"{type(exc).__name__}: {exc}"})
            return
        self._send_json(200, {"text": text})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--port", type=int, default=8012)
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"])
    args = parser.parse_args(argv)

    import torch
    from transformers import AutoModelForMultimodalLM, AutoProcessor

    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float32
    print(f"loading {args.model_id} on {args.device} ({args.dtype}) ...", flush=True)
    processor = AutoProcessor.from_pretrained(args.model_id)
    model = AutoModelForMultimodalLM.from_pretrained(
        args.model_id, dtype=dtype, device_map=args.device
    ).eval()
    print(f"model device: {model.device}", flush=True)

    def transcribe(
        payload: bytes, language: str | None = None, prompt: str | None = None
    ) -> str:
        suffix = ".wav"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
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
            generated = output_ids[:, inputs["input_ids"].shape[1] :]
            out = processor.decode(generated, return_format="transcription_only")
            return out[0] if isinstance(out, list) else out
        finally:
            Path(path).unlink(missing_ok=True)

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
