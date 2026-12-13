"""FastAPI gateway for speech models served by vLLM.

Run with::

    uvicorn app.main:app --host 0.0.0.0 --port 8100

The gateway fronts a single vLLM engine that serves exactly one model at a
time: either a Voxtral streaming-ASR model (realtime transcription) or a
Qwen3-TTS CustomVoice model (speech synthesis via vLLM-Omni).  Which model is
served is chosen at container start through ``MODEL``/``MODEL_FAMILY`` and can
be switched at runtime from the admin dashboard.

The public surface is intentionally small:

* ``GET  /health``                     liveness
* ``GET  /ready``                      readiness (checks vLLM ``/health``)
* ``GET  /v1/models``                 OpenAI-compatible model listing
* ``WS   /v1/realtime``               transparent vLLM/OpenAI realtime proxy
* ``WS   /v1/stream``                 simplified raw-PCM streaming protocol
* ``POST /v1/audio/transcriptions``   batch/near-real-time file uploads (STT)
* ``POST /v1/audio/speech``          text-to-speech synthesis (TTS models)
"""

from __future__ import annotations

import logging
import shutil
import tempfile
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import httpx
from fastapi import (
    Depends,
    FastAPI,
    File,
    Form,
    HTTPException,
    Request,
    UploadFile,
    WebSocket,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import (
    JSONResponse,
    PlainTextResponse,
    Response,
    StreamingResponse,
)
from starlette.background import BackgroundTask

from . import __version__
from .audio import (
    AudioConversionError,
    convert_to_pcm16,
    is_raw_pcm,
    save_upload,
)
from .auth import authenticate_http
from .batch import BatchTimeoutError, BatchTranscriptionError, transcribe_audio
from .config import Settings, get_settings
from .realtime import (
    SessionLimiter,
    handle_realtime_passthrough,
    handle_simple_stream,
)

logger = logging.getLogger(__name__)


def _configure_logging(settings: Settings) -> None:
    logging.basicConfig(
        level=getattr(logging, settings.log_level, logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


def _upstream_headers(settings: Settings) -> dict[str, str]:
    return (
        {"Authorization": f"Bearer {settings.vllm_api_key}"}
        if settings.vllm_api_key
        else {}
    )


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build the FastAPI application.

    ``settings`` can be supplied by tests; otherwise environment configuration
    is loaded once through :func:`get_settings`.
    """

    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        _configure_logging(settings)
        app.state.settings = settings
        app.state.limiter = SessionLimiter(
            settings.max_sessions,
            settings.session_acquire_timeout,
        )
        app.state.http_client = httpx.AsyncClient(
            timeout=httpx.Timeout(settings.upstream_connect_timeout)
        )
        app.state.started_at = time.time()
        # Capability-driven engine descriptors (EIFN-08): adapter instances
        # for the configured engines, built best-effort. Construction and
        # warm() perform no network I/O today; failures only degrade the
        # /v1/models capability payload, never startup.
        app.state.engine_capabilities = {"stt": None, "tts": None}
        app.state.engines_warmed = False
        try:
            from app.adapters.registry import infer_stt_backend, infer_tts_backend

            tts_base = settings.vllm_tts_base_url or settings.vllm_base_url
            stt_adapter = infer_stt_backend(
                settings.current_model(),
                base_url=settings.vllm_base_url,
                api_key=settings.vllm_api_key,
            )
            tts_adapter = infer_tts_backend(
                settings.current_tts_model(),
                base_url=tts_base,
                api_key=settings.vllm_api_key,
            )
            await stt_adapter.warm()
            await tts_adapter.warm()
            app.state.engine_capabilities = {
                "stt": stt_adapter.capabilities().to_dict(),
                "tts": tts_adapter.capabilities().to_dict(),
            }
            app.state.engines_warmed = True
        except Exception:
            logger.warning("Engine capability probe failed", exc_info=True)
        logger.info(
            "Starting %s v%s -> %s (model=%s, max_sessions=%d)",
            settings.app_name,
            __version__,
            settings.upstream_ws_url(settings.current_model()),
            settings.current_model(),
            settings.max_sessions,
        )
        try:
            yield
        finally:
            await app.state.http_client.aclose()
            logger.info("Stopped %s", settings.app_name)

    app = FastAPI(
        title="VoxStack API",
        description=(
            "Multi-model speech gateway: Voxtral realtime transcription and "
            "Qwen3-TTS speech synthesis served by vLLM."
        ),
        version=__version__,
        lifespan=lifespan,
    )
    app.state.settings = settings

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    async def require_api_key(request: Request) -> None:
        authenticate_http(request, request.app.state.settings)

    def _engine_caps(request: Request, role: str) -> dict:
        state = getattr(request.app.state, "engine_capabilities", None) or {}
        caps = (state.get(role) if isinstance(state, dict) else None) or {}
        return caps if isinstance(caps, dict) else {}

    def _reject(code: str, message: str, status: int) -> JSONResponse:
        return JSONResponse(
            status_code=status,
            content={"message": message, "code": code, "retryable": False},
        )

    def _check_language(caps: dict, language: str | None) -> JSONResponse | None:
        declared = caps.get("languages") or []
        if language and declared and language not in declared:
            return _reject(
                "unsupported_language",
                f"Engine declares no support for language: {language}",
                400,
            )
        return None

    def _check_voice(caps: dict, voice: str | None) -> JSONResponse | None:
        catalog = caps.get("voices") or []
        if not voice or not catalog:
            return None
        known = {str(v).lower() for v in catalog}
        if voice.lower() in known:
            return None
        if voice.startswith("clone:") and caps.get("voice_cloning"):
            return None
        return _reject("invalid_voice", f"Unknown voice: {voice}", 400)

    # ------------------------------------------------------------------
    # Health / metadata
    # ------------------------------------------------------------------
    @app.get("/", include_in_schema=False)
    async def root() -> dict[str, str]:
        return {
            "service": settings.app_name,
            "version": __version__,
            "docs": "/docs",
            "health": "/health",
        }

    @app.get("/health")
    async def health(request: Request) -> dict[str, object]:
        limiter: SessionLimiter = request.app.state.limiter
        return {
            "status": "ok",
            "service": settings.app_name,
            "version": __version__,
            "model": settings.current_model(),
            "tts_model": settings.current_tts_model(),
            "active_sessions": limiter.active,
            "max_sessions": limiter.limit,
            "uptime_seconds": round(time.time() - request.app.state.started_at, 1),
        }

    @app.get("/ready")
    async def ready(request: Request) -> JSONResponse:
        client: httpx.AsyncClient = request.app.state.http_client
        url = settings.upstream_http_url("/health")
        # Readiness is gated on warm() (EIFN-08): descriptors built and warm
        # done in lifespan. Reported on every branch; upstream reachable but
        # unwarm is warming, not ready.
        warmed = bool(getattr(request.app.state, "engines_warmed", False))
        caps = getattr(request.app.state, "engine_capabilities", {}) or {}
        engines = {
            "warmed": warmed,
            "stt": (caps.get("stt") or {}).get("id"),
            "tts": (caps.get("tts") or {}).get("id"),
        }
        try:
            response = await client.get(
                url,
                headers=_upstream_headers(settings),
                timeout=min(settings.upstream_connect_timeout, 10.0),
            )
        except Exception as exc:
            return JSONResponse(
                status_code=503,
                content={
                    "status": "unavailable",
                    "upstream": url,
                    "error": str(exc),
                    **engines,
                },
            )

        if response.status_code != 200:
            return JSONResponse(
                status_code=503,
                content={
                    "status": "unavailable",
                    "upstream": url,
                    "upstream_status": response.status_code,
                    **engines,
                },
            )

        if not warmed:
            return JSONResponse(
                status_code=503,
                content={"status": "warming", "upstream": url, **engines},
            )
        return JSONResponse(
            status_code=200,
            content={"status": "ready", "upstream": url, **engines},
        )

    @app.get("/v1/models", dependencies=[Depends(require_api_key)])
    async def list_models(request: Request) -> dict[str, object]:
        stt_model = settings.current_model()
        tts_model = settings.current_tts_model()
        caps = getattr(request.app.state, "engine_capabilities", {}) or {}
        entries = []
        for role, model in (("stt", stt_model), ("tts", tts_model)):
            if any(entry["id"] == model for entry in entries):
                continue
            owner = model.split("/")[0] if "/" in model else "voxstack"
            entry: dict[str, object] = {
                "id": model,
                "object": "model",
                "created": 0,
                "owned_by": owner,
                "root": model,
            }
            if caps.get(role):
                entry["capabilities"] = caps[role]
            entries.append(entry)
        return {"object": "list", "data": entries}

    # ------------------------------------------------------------------
    # Engine proxy: one front door for every custom engine (/engines/*)
    # ------------------------------------------------------------------
    @app.get("/engines", dependencies=[Depends(require_api_key)])
    async def list_engines() -> dict[str, object]:
        from app.config import CUSTOM_ENGINE_ROLES, ENGINE_FAMILIES

        data: list[dict[str, object]] = [
            {
                "id": family,
                "object": "engine",
                "url": settings.engine_base_url(family),
                "role": CUSTOM_ENGINE_ROLES.get(family, "stt"),
                "runtime": "custom-harness",
            }
            for family in ENGINE_FAMILIES
        ]
        # Resident vLLM slots: same inventory, not proxy targets. Apps use
        # this (not catalog rows or factory active) to discover what is
        # configured; readiness comes from /ready and /v1/models.
        data.extend(
            [
                {
                    "id": "voxtral",
                    "object": "engine",
                    "url": settings.vllm_base_url,
                    "role": "stt",
                    "runtime": "vllm",
                    "model": settings.current_model(),
                },
                {
                    "id": "qwen3-tts",
                    "object": "engine",
                    "url": settings.tts_base_url(),
                    "role": "tts",
                    "runtime": "vllm-omni",
                    "model": settings.current_tts_model(),
                },
            ]
        )
        return {"object": "list", "data": data}

    @app.api_route(
        "/engines/{family}/{path:path}",
        methods=["GET", "POST", "PUT", "DELETE"],
        dependencies=[Depends(require_api_key)],
    )
    async def proxy_engine(family: str, path: str, request: Request) -> Response:
        from app.config import ENGINE_FAMILIES

        if family not in ENGINE_FAMILIES:
            return JSONResponse(
                status_code=404,
                content={
                    "message": f"Unknown engine family: {family}",
                    "code": "unsupported_capability",
                    "retryable": False,
                },
            )
        upstream = f"{settings.engine_base_url(family)}/{path}"
        if request.url.query:
            upstream += f"?{request.url.query}"
        # Bounded body read: content-length gate first, then a capped stream
        # so chunked uploads cannot OOM the gateway.
        try:
            declared = int(request.headers.get("content-length", "") or 0)
        except ValueError:
            declared = 0
        if declared > settings.max_upload_bytes:
            return JSONResponse(
                status_code=413,
                content={
                    "message": "Upload exceeds the configured limit",
                    "code": "audio_too_long",
                    "retryable": False,
                },
            )
        parts: list[bytes] = []
        total = 0
        async for piece in request.stream():
            total += len(piece)
            if total > settings.max_upload_bytes:
                return JSONResponse(
                    status_code=413,
                    content={
                        "message": "Upload exceeds the configured limit",
                        "code": "audio_too_long",
                        "retryable": False,
                    },
                )
            parts.append(piece)
        body = b"".join(parts)
        # Never forward client credentials upstream; engines on the trusted
        # network are open (per-engine keys are a follow-up).
        skip = {"host", "connection", "transfer-encoding", "content-length",
                "authorization", "x-api-key"}
        forwarded = {k: v for k, v in request.headers.items() if k.lower() not in skip}
        client: httpx.AsyncClient = request.app.state.http_client
        timeout = httpx.Timeout(settings.upstream_connect_timeout,
                                read=settings.engine_proxy_timeout)
        try:
            upstream_request = client.build_request(
                request.method, upstream, headers=forwarded, content=body,
                timeout=timeout,
            )
            upstream_response = await client.send(upstream_request, stream=True)
        except httpx.HTTPError as exc:
            return JSONResponse(
                status_code=502,
                content={
                    "message": f"Engine {family} unreachable: {exc}",
                    "code": "internal",
                    "retryable": True,
                },
            )
        media = upstream_response.headers.get("content-type", "application/octet-stream")

        async def relay() -> AsyncIterator[bytes]:
            async for chunk in upstream_response.aiter_raw():
                yield chunk

        return StreamingResponse(
            relay(),
            status_code=upstream_response.status_code,
            media_type=media,
            background=BackgroundTask(upstream_response.aclose),
        )

    # ------------------------------------------------------------------
    # Realtime WebSockets
    # ------------------------------------------------------------------
    @app.websocket("/v1/realtime")
    async def realtime_endpoint(websocket: WebSocket) -> None:
        await handle_realtime_passthrough(
            websocket,
            websocket.app.state.settings,
            websocket.app.state.limiter,
        )

    @app.websocket("/v1/stream")
    async def stream_endpoint(websocket: WebSocket) -> None:
        await handle_simple_stream(
            websocket,
            websocket.app.state.settings,
            websocket.app.state.limiter,
        )

    # ------------------------------------------------------------------
    # Batch transcription
    # ------------------------------------------------------------------
    @app.post("/v1/audio/transcriptions", dependencies=[Depends(require_api_key)])
    async def transcribe(
        request: Request,
        file: Annotated[UploadFile, File(...)],
        model: Annotated[str | None, Form()] = None,
        language: Annotated[str | None, Form()] = None,
        prompt: Annotated[str | None, Form()] = None,
        response_format: Annotated[str, Form()] = "json",
    ):
        limiter: SessionLimiter = request.app.state.limiter
        if not await limiter.acquire():
            raise HTTPException(
                status_code=503,
                detail="Too many active transcription sessions; retry shortly",
            )

        rejected = _check_language(_engine_caps(request, "stt"), language)
        if rejected is not None:
            limiter.release()
            return rejected

        tmpdir = Path(tempfile.mkdtemp(prefix="voxstack-batch-"))
        try:
            filename = file.filename or "upload"
            suffix = Path(filename).suffix
            if len(suffix) > 12:
                suffix = ".bin"
            input_path = tmpdir / f"input{suffix or '.bin'}"

            await save_upload(file, input_path, max_bytes=settings.max_upload_bytes)

            if is_raw_pcm(file.filename, file.content_type):
                pcm_path = input_path
                if pcm_path.stat().st_size % 2:
                    raise AudioConversionError(
                        "Raw PCM must contain an even number of bytes (16-bit samples)"
                    )
            else:
                pcm_path = tmpdir / "audio.pcm"
                await convert_to_pcm16(input_path, pcm_path, settings)

            pcm_size = pcm_path.stat().st_size
            max_audio_bytes = (
                int(settings.max_audio_seconds * settings.sample_rate * 2)
                if settings.max_audio_seconds
                else 0
            )
            if max_audio_bytes and pcm_size > max_audio_bytes:
                raise AudioConversionError(
                    "Audio is longer than the configured limit of "
                    f"{settings.max_audio_seconds:g}s"
                )

            result = await transcribe_audio(
                settings,
                pcm_path,
                model=model or settings.current_model(),
                language=language,
                prompt=prompt,
                timeout=settings.batch_timeout,
            )

            duration = pcm_size / (settings.sample_rate * 2)
            if response_format == "text":
                return PlainTextResponse(result["text"])

            if response_format == "verbose_json":
                return {
                    "task": "transcribe",
                    "language": language,
                    "duration": round(duration, 3),
                    "text": result["text"],
                    "model": result["model"],
                    "usage": result.get("usage"),
                }

            return {"text": result["text"]}
        except AudioConversionError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except BatchTimeoutError as exc:
            raise HTTPException(
                status_code=504, detail="Timed out while talking to vLLM"
            ) from exc
        except BatchTranscriptionError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        finally:
            limiter.release()
            shutil.rmtree(tmpdir, ignore_errors=True)

    # ------------------------------------------------------------------
    # Voice resources (cloning reference samples for capable engines)
    # ------------------------------------------------------------------
    @app.post("/v1/voices", dependencies=[Depends(require_api_key)])
    async def upload_voice(
        file: Annotated[UploadFile, File(...)],
        name: Annotated[str | None, Form()] = None,
    ) -> dict[str, object]:
        """Store a cloning reference sample, minting a ``clone:<id>`` reference.

        The sample is validated (non-empty, within size limits, decodable
        audio) and stored under ``voices_dir`` shared with cloning-capable
        engines. Engine-side enforcement (rejection when cloning is
        disabled) lives in the adapter (``invalid_voice``); full
        capability-gated routing arrives in EIFN-08.
        """
        import hashlib

        tmpdir = Path(tempfile.mkdtemp(prefix="voxstack-voice-"))
        try:
            input_path = tmpdir / "upload.bin"
            try:
                size = await save_upload(
                    file, input_path, max_bytes=settings.max_upload_bytes
                )
            except AudioConversionError as exc:
                status = 413 if "exceeds" in str(exc) else 400
                raise HTTPException(status_code=status, detail=str(exc)) from exc
            raw = input_path.read_bytes()
            voice_id = hashlib.sha256(raw).hexdigest()[:16]
            suffix = Path(file.filename or "").suffix[:12] or ".wav"
            voices_dir = Path(settings.voices_dir)
            voices_dir.mkdir(parents=True, exist_ok=True)
            stored = voices_dir / f"{voice_id}{suffix}"
            if not stored.exists():
                stored.write_bytes(raw)
            # Prove decodability: WAV parses directly, anything else must
            # survive an ffmpeg transcode (same helpers as batch uploads).
            try:
                from app.adapters.audio import wav_to_pcm16

                wav_to_pcm16(raw)
            except ValueError:
                probe = tmpdir / "probe.pcm"
                try:
                    await convert_to_pcm16(stored, probe, settings)
                except AudioConversionError as exc:
                    stored.unlink(missing_ok=True)
                    raise HTTPException(
                        status_code=400,
                        detail=f"Reference sample is not decodable audio: {exc}",
                    ) from exc
            logger.info(
                "Voice upload: id=%s name=%s bytes=%d", voice_id, name, size
            )
            return {
                "voice_id": f"clone:{voice_id}",
                "name": name or file.filename or voice_id,
                "bytes": size,
            }
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

    # ------------------------------------------------------------------
    # Text-to-speech (served when the engine runs a Qwen3-TTS model)
    # ------------------------------------------------------------------
    @app.post("/v1/audio/speech", dependencies=[Depends(require_api_key)])
    async def text_to_speech(request: Request) -> Response:
        try:
            payload = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail="Invalid JSON body") from exc
        if not isinstance(payload, dict):
            raise HTTPException(status_code=400, detail="Request body must be a JSON object")
        if not payload.get("input"):
            raise HTTPException(status_code=400, detail="Field 'input' is required")

        caps = _engine_caps(request, "tts")
        rejected = _check_voice(caps, payload.get("voice")) or _check_language(
            caps, payload.get("language")
        )
        if rejected is not None:
            return rejected

        body = dict(payload)
        body.setdefault("model", settings.current_tts_model())

        client: httpx.AsyncClient = request.app.state.http_client
        url = settings.tts_http_url(settings.vllm_tts_path)
        headers = _upstream_headers(settings)
        timeout = httpx.Timeout(
            settings.tts_timeout, connect=settings.upstream_connect_timeout
        )

        # Clients opt into streaming with the same ``"stream": true`` flag the
        # engine understands.  In that mode vLLM-Omni answers with SSE frames
        # of base64 PCM, so pass bytes through as they arrive instead of
        # waiting for the whole utterance.  Non-streaming requests keep the
        # buffered behaviour and upstream error responses are still returned
        # verbatim with their status code.
        logger.debug(
            "TTS dispatch: model=%s voice=%s chars=%d stream=%s",
            body.get("model"),
            body.get("voice"),
            len(str(body.get("input", ""))),
            bool(body.get("stream")),
        )
        if not body.get("stream"):
            try:
                upstream = await client.post(
                    url,
                    headers=headers,
                    json=body,
                    timeout=timeout,
                )
            except httpx.HTTPError as exc:
                raise HTTPException(
                    status_code=502, detail=f"Timed out while talking to vLLM: {exc}"
                ) from exc

            if upstream.status_code != 200:
                # Relayed verbatim below, but also logged: the upstream JSON
                # error body is what tells a dead engine from a bad request.
                logger.warning(
                    "TTS upstream %s model=%s voice=%s chars=%d: HTTP %d: %.300s",
                    url,
                    body.get("model"),
                    body.get("voice"),
                    len(str(body.get("input", ""))),
                    upstream.status_code,
                    upstream.content[:1200].decode("utf-8", "replace"),
                )
            media_type = upstream.headers.get(
                "content-type", "application/octet-stream"
            )
            return Response(
                content=upstream.content,
                status_code=upstream.status_code,
                media_type=media_type,
            )

        upstream_request = client.build_request(
            "POST", url, headers=headers, json=body, timeout=timeout
        )
        try:
            upstream = await client.send(upstream_request, stream=True)
        except httpx.HTTPError as exc:
            raise HTTPException(
                status_code=502, detail=f"Timed out while talking to vLLM: {exc}"
            ) from exc

        media_type = upstream.headers.get("content-type", "audio/wav")
        if upstream.status_code != 200:
            content = await upstream.aread()
            await upstream.aclose()
            logger.warning(
                "TTS upstream %s model=%s voice=%s chars=%d: HTTP %d: %.300s",
                url,
                body.get("model"),
                body.get("voice"),
                len(str(body.get("input", ""))),
                upstream.status_code,
                content.decode("utf-8", "replace"),
            )
            return Response(
                content=content,
                status_code=upstream.status_code,
                media_type=media_type,
            )

        async def relay() -> AsyncIterator[bytes]:
            async for chunk in upstream.aiter_raw():
                yield chunk

        response_headers: dict[str, str] = {}
        if "text/event-stream" in media_type.lower():
            # Ask intermediaries not to buffer the event stream.
            response_headers = {
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            }
        return StreamingResponse(
            relay(),
            status_code=upstream.status_code,
            media_type=media_type,
            headers=response_headers,
            background=BackgroundTask(upstream.aclose),
        )

    return app


app = create_app()
