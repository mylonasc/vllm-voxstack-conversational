#!/usr/bin/env python3
"""Minimal batch transcription server around faster-whisper (spike quality).

SYSTRAN faster-whisper (CTranslate2) exposes a Python API but no server.
This wraps ``WhisperModel.transcribe`` in the OpenAI
``POST /v1/audio/transcriptions`` contract that ``app/adapters/whisper.py``
speaks, for use as the established WER baseline. Not for production:
stdlib ``ThreadingHTTPServer``, no auth, one model instance. Usage::

    python server.py --model-size base --device cpu --compute-type int8 --port 8019
"""

from __future__ import annotations

import argparse
import cgi
import contextlib
import json
import sys
import tempfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


class Handler(BaseHTTPRequestHandler):
    server_version = "faster-whisper-spike/1"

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
        if not payload:
            self._send_json(400, {"error": "empty file"})
            return
        language = None
        if "language" in form:
            with contextlib.suppress(TypeError, ValueError):
                language = str(form.getvalue("language")) or None
        verbose = "verbose_json" in str(form.getvalue("response_format", ""))
        try:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                # The adapter contract posts raw PCM16 mono (no WAV header);
                # wrap it as 16 kHz mono so the decoder always sees a WAV.
                # Real WAV uploads pass through untouched (RIFF sniffed).
                body = payload
                if body[:4] != b"RIFF":
                    import io
                    import wave

                    buffer = io.BytesIO()
                    with wave.open(buffer, "wb") as wav:
                        wav.setnchannels(1)
                        wav.setsampwidth(2)
                        wav.setframerate(16000)
                        wav.writeframes(body)
                    body = buffer.getvalue()
                tmp.write(body)
                path = tmp.name
            try:
                result = self.server.transcribe(path, language, verbose)  # type: ignore[attr-defined]
            finally:
                Path(path).unlink(missing_ok=True)
        except Exception as exc:  # noqa: BLE001 - report inference failure
            self._send_json(500, {"error": f"{type(exc).__name__}: {exc}"})
            return
        self._send_json(200, result)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-size", default="base")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--compute-type", default="int8")
    parser.add_argument("--port", type=int, default=8019)
    args = parser.parse_args(argv)

    from faster_whisper import WhisperModel

    print(f"loading faster-whisper {args.model_size} ({args.device}) ...", flush=True)
    model = WhisperModel(
        args.model_size, device=args.device, compute_type=args.compute_type
    )

    def transcribe(path: str, language: str | None, verbose: bool) -> dict:
        segments, info = model.transcribe(
            path, language=language, word_timestamps=verbose
        )
        words: list[dict] = []
        texts: list[str] = []
        for segment in segments:
            texts.append(segment.text)
            if verbose and segment.words:
                for word in segment.words:
                    words.append(
                        {
                            "word": word.word,
                            "start": word.start,
                            "end": word.end,
                        }
                    )
        payload: dict = {
            "text": "".join(texts).strip(),
            "language": getattr(info, "language", None) or language,
        }
        if verbose:
            payload["words"] = words
        return payload

    server = ThreadingHTTPServer(("0.0.0.0", args.port), Handler)
    server.daemon_threads = True
    server.transcribe = transcribe  # type: ignore[attr-defined]
    print(f"serving on :{args.port} (device={args.device})", flush=True)
    with contextlib.suppress(KeyboardInterrupt):
        server.serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
