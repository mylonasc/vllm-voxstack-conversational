"""Shared production serving layer for custom engine containers (EIFN-10).

Replaces six bespoke stdlib servers with one hardened surface. Engines keep
their model loading + inference; all HTTP, lifecycle and guardrails live
here. Zero in-repo dependencies (stdlib + fastapi + uvicorn only) so engine
images COPY this directory without the app tree.

Provided per process:
- GET /health (liveness), GET /ready (warm-gated readiness),
  GET /v1/models (the engine's v0.2 capability record).
- POST /v1/audio/transcriptions (STT) / POST /v1/audio/speech (TTS),
  registered by the engine with a plain handler function.
- Auth (ENGINE_API_KEY, open when unset), upload size limits, typed error
  envelope {"message","code","retryable"}, lock + bounded queue with
  429 + depth, warmup hook, request-id access logs, graceful shutdown
  (via uvicorn).
"""

from __future__ import annotations

import asyncio
import base64
import inspect
import json
import logging
import time
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Annotated, Any

from fastapi import Depends, FastAPI, File, Form, Request, UploadFile
from fastapi.responses import JSONResponse, Response

logger = logging.getLogger("engine_harness")


class HarnessError(RuntimeError):
    """Typed engine failure. Handlers raise this; the harness renders it."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "internal",
        status: int = 500,
        retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.status = status
        self.retryable = retryable


def _error_body(code: str, message: str, retryable: bool) -> dict[str, Any]:
    return {"message": message, "code": code, "retryable": retryable}


_SENTINEL = object()


async def _invoke(handler: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Run a handler without blocking the event loop.

    Native async functions/generators run inline; sync functions run in a
    worker thread; sync generators are bridged piece-by-piece so token
    streaming (Pocket) keeps its TTFA.
    """
    if inspect.isasyncgenfunction(handler) or inspect.iscoroutinefunction(handler):
        return handler(*args, **kwargs)
    result = await asyncio.to_thread(handler, *args, **kwargs)
    return result


async def _collect(chunks: Any) -> list[tuple[bytes, int]]:
    """Eagerly normalize a handler result (buffered WAV path only)."""
    return [item async for item in _aiterate(chunks)]


async def _aiterate(result: Any) -> AsyncIterator[tuple[bytes, int]]:
    """Lazily normalize a handler result to (pcm, rate) pairs.

    Native async iterables stream inline; sync generators are bridged
    piece-by-piece so token streaming keeps its TTFA; lists are replayed.
    """
    if hasattr(result, "__aiter__"):
        async for item in result:
            yield _coerce_chunk(item)
        return
    if isinstance(result, (bytes, str)):
        raise HarnessError("TTS handler must yield (pcm, sample_rate) tuples",
                           code="internal", status=500)
    if inspect.isgenerator(result) or hasattr(result, "__next__"):
        it = iter(result)  # type: ignore[call-overload]
        while True:
            try:
                item = await asyncio.to_thread(next, it, _SENTINEL)
            except StopIteration:
                return
            if item is _SENTINEL:
                return
            yield _coerce_chunk(item)
        return
    if isinstance(result, (list, tuple)):
        for item in result:
            yield _coerce_chunk(item)
        return
    yield _coerce_chunk(result)


def _coerce_chunk(item: Any) -> tuple[bytes, int]:
    if isinstance(item, (list, tuple)):
        pcm, rate = item[0], int(item[1])
    else:
        raise HarnessError("TTS handler must yield (pcm, sample_rate) tuples",
                           code="internal", status=500)
    if not isinstance(pcm, (bytes, bytearray)):
        raise HarnessError("TTS handler must yield raw PCM bytes",
                           code="internal", status=500)
    return bytes(pcm), rate


KNOWN_STT_FIELDS = {"file", "model", "language", "prompt", "response_format"}
KNOWN_TTS_FIELDS = {"model", "input", "voice", "language", "style",
                    "response_format", "stream"}


class _Lane:
    """One running turn plus a bounded waiting queue (twin of
    app/adapters/lane.SingleLaneExecutor, dependency-free)."""

    def __init__(self, running: int, queue_depth: int) -> None:
        self._run = asyncio.Semaphore(running)
        self._state = asyncio.Lock()
        self._held = 0
        self._permits = running + queue_depth
        self.queue_depth = queue_depth

    def slot(self):  # asynccontextmanager
        return self._slot()

    @asynccontextmanager
    async def _slot(self) -> AsyncIterator[None]:
        async with self._state:
            if self._held >= self._permits:
                raise HarnessError(
                    f"engine overloaded (queue depth {self.queue_depth})",
                    code="engine_overloaded",
                    status=429,
                    retryable=True,
                )
            self._held += 1
        try:
            async with self._run:
                yield
        finally:
            async with self._state:
                self._held -= 1


def _wav_body(pcm: bytes, rate: int) -> bytes:
    import struct

    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF", 36 + len(pcm), b"WAVE", b"fmt ", 16, 1, 1,
        rate, rate * 2, 2, 16, b"data", len(pcm),
    )
    return header + pcm


class EngineHarness:
    """Production HTTP surface around one engine's inference functions."""

    def __init__(
        self,
        *,
        record: dict[str, Any],
        warm_fn: Callable[[], Any] | None = None,
        stt_handler: Callable[..., Any] | None = None,
        tts_handler: Callable[..., Any] | None = None,
        api_key: str | None = None,
        max_upload_bytes: int = 512 * 1024 * 1024,
        queue_depth: int | None = None,
        max_concurrent: int = 32,
    ) -> None:
        self.record = record
        self.warm_fn = warm_fn
        self.stt_handler = stt_handler
        self.tts_handler = tts_handler
        self.api_key = api_key
        self.max_upload_bytes = max_upload_bytes
        single_lane = record.get("concurrency") == "single-lane"
        depth = record.get("queue_depth", 4) if queue_depth is None else queue_depth
        if single_lane:
            self.lane = _Lane(1, int(depth))
        else:
            self.lane = _Lane(max_concurrent, 0)
        self.warmed = False
        self.warm_error: str | None = None

    # -- app ------------------------------------------------------------
    def create_app(self) -> FastAPI:
        @asynccontextmanager
        async def lifespan(app: FastAPI) -> AsyncIterator[None]:
            app.state.harness = self
            logging.basicConfig(
                level=logging.INFO,
                format="%(asctime)s %(levelname)s %(name)s %(message)s",
            )
            if self.warm_fn is not None:
                try:
                    result = self.warm_fn()
                    if inspect.isawaitable(result):
                        await result
                    self.warmed = True
                    logger.info("warmup complete")
                except Exception as exc:  # noqa: BLE001 - report, stay up
                    self.warm_error = str(exc)
                    logger.warning("warmup failed: %s", exc)
            else:
                self.warmed = True
            yield

        app = FastAPI(lifespan=lifespan)

        @app.middleware("http")
        async def request_id(request: Request, call_next):  # type: ignore[no-untyped-def]
            rid = request.headers.get("x-request-id", uuid.uuid4().hex[:12])
            start = time.perf_counter()
            try:
                response = await call_next(request)
            except Exception:
                logger.exception("request %s failed", rid)
                raise
            elapsed = (time.perf_counter() - start) * 1000
            logger.info("%s %s -> %s %.0fms", request.method, request.url.path,
                        response.status_code, elapsed)
            response.headers["x-request-id"] = rid
            return response

        async def require_key(request: Request) -> None:
            if not self.api_key:
                return
            provided = (
                request.headers.get("authorization", "").removeprefix("Bearer ").strip()
                or request.headers.get("x-api-key", "")
                or request.query_params.get("api_key", "")
            )
            if provided != self.api_key:
                from fastapi import HTTPException

                raise HTTPException(status_code=401, detail="Invalid or missing API key")

        @app.get("/health")
        async def health() -> dict[str, str]:
            return {"status": "ok"}

        @app.get("/ready")
        async def ready() -> JSONResponse:
            if self.warmed:
                return JSONResponse({"status": "ready"})
            return JSONResponse(
                status_code=503,
                content={"status": "warming" if not self.warm_error else "warm-failed",
                         "error": self.warm_error},
                headers={"Retry-After": "15"},
            )

        @app.get("/v1/models", dependencies=[Depends(require_key)])
        async def models() -> dict[str, Any]:
            rid = self.record.get("id", "engine")
            owner = rid.split("/")[0] if "/" in rid else "voxstack"
            return {
                "object": "list",
                "data": [{
                    "id": rid, "object": "model", "created": 0,
                    "owned_by": owner, "capabilities": self.record,
                }],
            }

        if self.stt_handler is not None:
            self._add_transcriptions(app, require_key)
        if self.tts_handler is not None:
            self._add_speech(app, require_key)
        return app

    # -- endpoints ------------------------------------------------------
    def _add_transcriptions(self, app: FastAPI, require_key: Any) -> None:
        @app.post("/v1/audio/transcriptions", dependencies=[Depends(require_key)])
        async def transcribe(
            request: Request,
            file: Annotated[UploadFile, File()],
            model: Annotated[str | None, Form()] = None,
            language: Annotated[str | None, Form()] = None,
            prompt: Annotated[str | None, Form()] = None,
            response_format: Annotated[str, Form()] = "json",
        ) -> JSONResponse:
            form = await request.form()
            extras = {k: str(v) for k, v in form.items()
                      if k not in KNOWN_STT_FIELDS and not hasattr(v, "read")}
            declared = set(self.record.get("extras") or [])
            unknown = sorted(k for k in extras if k not in declared)
            if unknown:
                return _typed(422, "unsupported_capability",
                              f"Engine declares no support for extras: {', '.join(unknown)}",
                              False)
            raw = await file.read()
            if len(raw) > self.max_upload_bytes:
                return _typed(413, "audio_too_long",
                              f"Upload exceeds {self.max_upload_bytes} bytes", False)
            if not raw:
                return _typed(400, "bad_audio", "Audio is empty", False)
            denied = self._check_language(language)
            if denied is not None:
                return denied
            try:
                async with self.lane.slot():
                    result = await _invoke(
                        self.stt_handler, raw, language=language, prompt=prompt,
                        response_format=response_format, extras=extras)
            except HarnessError as exc:
                return _typed(exc.status, exc.code, str(exc), exc.retryable)
            except Exception as exc:  # noqa: BLE001 - engine fault
                logger.exception("transcription failed")
                return _typed(500, "internal", f"{type(exc).__name__}: {exc}", False)
            if not isinstance(result, dict):
                return _typed(500, "internal", "Handler returned non-JSON", False)
            return JSONResponse(result)

    def _add_speech(self, app: FastAPI, require_key: Any) -> None:
        @app.post("/v1/audio/speech", dependencies=[Depends(require_key)])
        async def speak(request: Request) -> Response:
            try:
                payload = await request.json()
            except ValueError:
                return _typed(400, "bad_audio", "Invalid JSON body", False)
            if not isinstance(payload, dict) or not payload.get("input"):
                return _typed(400, "bad_audio", "Field 'input' is required", False)
            voice = str(payload.get("voice", ""))
            denied = self._check_voice(voice) or self._check_language(
                payload.get("language"))
            if denied is not None:
                return denied
            stream = bool(payload.get("stream", False))
            text = str(payload["input"])
            language = payload.get("language")
            style = payload.get("style")
            extras = {k: v for k, v in payload.items() if k not in KNOWN_TTS_FIELDS}
            declared = set(self.record.get("extras") or [])
            unknown = sorted(k for k in extras if k not in declared)
            if unknown:
                return _typed(422, "unsupported_capability",
                              f"Engine declares no support for extras: {', '.join(unknown)}",
                              False)
            try:
                async with self.lane.slot():
                    result = await _invoke(
                        self.tts_handler, text, voice=voice, language=language,
                        style=style, extras=extras)
                    if stream:
                        return await self._streaming_response(result)
                    collected = await _collect(result)
            except HarnessError as exc:
                return _typed(exc.status, exc.code, str(exc), exc.retryable)
            except Exception as exc:  # noqa: BLE001 - engine fault
                logger.exception("synthesis failed")
                return _typed(500, "internal", f"{type(exc).__name__}: {exc}", False)
            if not collected:
                return _typed(500, "internal", "Synthesis returned no audio", False)
            pcm = b"".join(p for p, _ in collected)
            return Response(content=_wav_body(pcm, collected[0][1]),
                            media_type="audio/wav")

    async def _streaming_response(self, result: Any) -> Response:
        """SSE with per-piece delivery: the first chunk gates the 200."""
        from fastapi.responses import StreamingResponse

        agen = _aiterate(result)
        try:
            first = await agen.__anext__()
        except StopAsyncIteration:
            return _typed(500, "internal", "Synthesis returned no audio", False)
        except HarnessError as exc:
            return _typed(exc.status, exc.code, str(exc), exc.retryable)
        except Exception as exc:  # noqa: BLE001 - engine fault
            logger.exception("synthesis failed")
            return _typed(500, "internal", f"{type(exc).__name__}: {exc}", False)

        async def body() -> AsyncIterator[bytes]:
            seq = 0
            try:
                chunk = first
                while True:
                    pcm, rate = chunk
                    if pcm:
                        yield ("data: " + json.dumps(
                            {"audio": base64.b64encode(pcm).decode(),
                             "sample_rate": rate, "seq": seq}) + "\n\n").encode()
                        seq += 1
                    try:
                        chunk = await agen.__anext__()
                    except StopAsyncIteration:
                        break
                yield b"data: [DONE]\n\n"
            except HarnessError as exc:
                # Mid-stream failures truncate the stream; the adapter turns
                # a missing [DONE] into a typed error instead of silence.
                logger.warning("synthesis stream failed: %s", exc)
            except Exception:  # noqa: BLE001 - engine fault mid-stream
                logger.exception("synthesis stream failed")

        return StreamingResponse(body(), media_type="text/event-stream")


    # -- validation -----------------------------------------------------
    def _check_language(self, language: str | None) -> JSONResponse | None:
        declared = self.record.get("languages") or []
        if language and declared and language not in declared:
            return _typed(400, "unsupported_language",
                          f"Engine declares no support for language: {language}", False)
        return None

    def _check_voice(self, voice: str) -> JSONResponse | None:
        catalog = self.record.get("voices") or []
        if not voice or not catalog:
            return None
        known = {str(v).lower() for v in catalog}
        if voice.lower() in known:
            return None
        kinds = self.record.get("voice_ref_kinds") or ["name"]
        if voice.startswith("clone:") and "clone" in kinds:
            if self.record.get("voice_cloning"):
                return None
            return _typed(400, "invalid_voice", "Voice cloning is disabled", False)
        if "audio" in kinds and (
                voice.startswith(("hf://", "/", "./", "../"))
                or voice.lower().endswith((".wav", ".mp3", ".flac", ".ogg", ".m4a"))):
            return None
        return _typed(400, "invalid_voice", f"Unknown voice: {voice}", False)


def _typed(status: int, code: str, message: str, retryable: bool) -> JSONResponse:
    return JSONResponse(status_code=status,
                        content=_error_body(code, message, retryable))


def serve(app: FastAPI, *, host: str = "0.0.0.0", port: int = 8000) -> None:
    """Run the harness app with graceful shutdown (uvicorn, SIGTERM drain)."""
    import uvicorn

    uvicorn.run(app, host=host, port=port, log_level="info",
                timeout_graceful_shutdown=30)
