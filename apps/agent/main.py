"""FastAPI entrypoint for the VoxStack voice agent.

* ``GET  /health`` liveness
* ``GET  /ready``  readiness (gateway reachable)
* ``GET  /v1/voices``  fixed voice catalog + uploaded clone voices
* ``POST /v1/voices``  upload a clone sample (only when voice cloning is on)
* ``WS   /ws``     one Pipecat voice pipeline per connection (raw 16 kHz PCM
  in, raw 16 kHz PCM out)
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from typing import Annotated

import httpx
from fastapi import (
    FastAPI,
    File,
    Form,
    Query,
    Request,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

from . import __version__
from .config import AgentSettings, get_settings
from .observe import SessionEvents
from .pipeline import run_voice_session
from .voices import VoiceStore, VoiceValidationError


def resolve_session_voice(
    store: VoiceStore, settings: AgentSettings, voice: str | None
) -> str | None:
    """Resolve a ``?voice=`` override to a usable voice name, or None.

    Accepts catalog names and ``clone:<id>`` ids of uploaded samples (only
    when cloning is enabled); anything else is rejected so a typo like the
    old default can never silently break synthesis again.
    """

    if not voice:
        return settings.tts_voice
    if voice in settings.tts_voice_list:
        return voice
    clone_id = VoiceStore.split_clone_id(voice)
    if clone_id is not None and settings.voice_cloning and store.get(clone_id):
        return voice
    logger.warning("Rejecting unknown voice %r", voice)
    return None

logger = logging.getLogger(__name__)


def _configure_logging(settings: AgentSettings) -> None:
    logging.basicConfig(
        level=getattr(logging, settings.log_level, logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


def create_app(settings: AgentSettings | None = None) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        _configure_logging(settings)
        app.state.settings = settings
        app.state.http_client = httpx.AsyncClient(timeout=httpx.Timeout(10.0))
        app.state.started_at = time.time()
        # Capability-driven selection (EIFN-08): learn the engines' declared
        # voices/models from the gateway; degrade to static config silently.
        app.state.engine_capabilities = {}
        try:
            from apps.agent.capabilities import fetch_engine_capabilities

            app.state.engine_capabilities = await fetch_engine_capabilities(
                settings.gateway_base_url,
                app.state.http_client,
                api_key=settings.gateway_api_key,
            )
            tts_caps = app.state.engine_capabilities.get("tts", {})
            if tts_caps.get("voices"):
                from apps.agent.capabilities import resolve_tts_voice

                settings.tts_voice = resolve_tts_voice(
                    settings.tts_voice,
                    [str(v) for v in tts_caps["voices"]],
                    cloning_ok=settings.voice_cloning,
                )
                logger.info(
                    "Gateway TTS catalog: %s (effective voice %s)",
                    ", ".join(str(v) for v in tts_caps["voices"]),
                    settings.tts_voice,
                )
        except Exception:
            logger.warning("Engine capability probe failed", exc_info=True)
        logger.info(
            "Starting %s v%s (gateway=%s, llm=%s, openai=%s)",
            settings.app_name,
            __version__,
            settings.gateway_base_url,
            settings.openai_model,
            "configured" if settings.openai_api_key else "MISSING",
        )
        try:
            yield
        finally:
            await app.state.http_client.aclose()
            logger.info("Stopped %s", settings.app_name)

    app = FastAPI(
        title="VoxStack Agent",
        description=(
            "Pipecat voice agent: gateway STT (Voxtral) + OpenAI LLM + "
            "gateway TTS (Qwen3-TTS)."
        ),
        version=__version__,
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.voice_store = VoiceStore()

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/", include_in_schema=False)
    async def root() -> dict[str, str]:
        return {
            "service": settings.app_name,
            "version": __version__,
            "docs": "/docs",
            "health": "/health",
            "websocket": "/ws",
        }

    @app.get("/health")
    async def health(request: Request) -> dict[str, object]:
        return {
            "status": "ok",
            "service": settings.app_name,
            "version": __version__,
            "gateway": settings.gateway_base_url,
            "llm_model": settings.openai_model,
            "openai_configured": bool(settings.openai_api_key),
            "uptime_seconds": round(time.time() - request.app.state.started_at, 1),
        }

    @app.get("/ready")
    async def ready(request: Request) -> JSONResponse:
        client: httpx.AsyncClient = request.app.state.http_client
        url = f"{settings.gateway_base_url}/health"
        try:
            response = await client.get(url, timeout=10.0)
        except Exception as exc:
            return JSONResponse(
                status_code=503,
                content={"status": "unavailable", "upstream": url, "error": str(exc)},
            )
        if response.status_code != 200:
            return JSONResponse(
                status_code=503,
                content={
                    "status": "unavailable",
                    "upstream": url,
                    "upstream_status": response.status_code,
                },
            )
        return JSONResponse(status_code=200, content={"status": "ready", "upstream": url})

    @app.get("/v1/voices")
    async def list_voices(request: Request) -> dict[str, object]:
        """Voice catalog for the UI dropdown, plus uploaded clone voices.

        ``voices`` is the operator-configured fixed catalog (valid names for
        the served TTS engine); ``cloned`` lists uploaded samples as
        ``clone:<id>`` entries when voice cloning is enabled.
        """

        settings: AgentSettings = request.app.state.settings
        store: VoiceStore = request.app.state.voice_store
        caps = getattr(request.app.state, "engine_capabilities", {}) or {}
        tts_caps = caps.get("tts") or {}
        # Prefer the engine-declared catalog when the gateway served one;
        # fall back to the operator-configured list otherwise.
        voices = list(tts_caps.get("voices") or settings.tts_voice_list)
        return {
            "voices": voices,
            "cloned": store.list() if settings.voice_cloning else [],
            "voice_cloning": settings.voice_cloning,
            "current": settings.tts_voice,
        }

    @app.post("/v1/voices", status_code=201)
    async def upload_voice(
        request: Request,
        file: Annotated[UploadFile, File()],
        name: Annotated[str, Form()] = "",
    ) -> dict[str, object]:
        """Store a recorded sample as a clone voice (requires cloning on)."""

        settings: AgentSettings = request.app.state.settings
        if not settings.voice_cloning:
            return JSONResponse(
                status_code=400,
                content={
                    "detail": "voice cloning is disabled (set AGENT_VOICE_CLONING=true "
                    "for a cloning-capable TTS engine)"
                },
            )
        payload = await file.read()
        store: VoiceStore = request.app.state.voice_store
        try:
            descriptor = store.add(name or file.filename or "sample", payload)
        except VoiceValidationError as exc:
            return JSONResponse(status_code=400, content={"detail": str(exc)})
        return JSONResponse(status_code=201, content=descriptor)

    @app.get("/events")
    async def events(
        session: Annotated[str, Query(min_length=1, max_length=64)],
    ) -> StreamingResponse:
        """Server-sent event stream of pipeline activity for one session.

        The browser opens this alongside ``/ws?session=<id>`` with the same
        id; the pipeline observer feeds it turns, partials, tokens and stage
        states as JSON lines.
        """

        queue = SessionEvents.register(session)

        async def stream() -> AsyncIterator[str]:
            yield f'data: {{"type": "connected", "session": {json.dumps(session)}}}\n\n'
            while True:
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=15.0)
                except asyncio.TimeoutError:
                    yield ": ping\n\n"
                    continue
                yield f"data: {json.dumps(event)}\n\n"

        return StreamingResponse(stream(), media_type="text/event-stream")

    @app.websocket("/ws")
    async def voice_endpoint(
        websocket: WebSocket,
        session: Annotated[str | None, Query(max_length=64)] = None,
        voice: Annotated[str | None, Query(max_length=64)] = None,
    ) -> None:
        if not settings.openai_api_key:
            await websocket.close(
                code=1011, reason="OPENAI_API_KEY is not configured"
            )
            return
        voice_name = resolve_session_voice(
            websocket.app.state.voice_store, settings, voice
        )
        if voice_name is None:
            await websocket.close(code=1008, reason=f"unknown voice {voice!r}")
            return
        await websocket.accept()
        session_id = (session or "").strip() or None
        if session_id:
            # A fresh id per Talk; re-registering drops any stale queue.
            SessionEvents.register(session_id)
        try:
            await run_voice_session(websocket, settings, session_id, voice_name)
        except WebSocketDisconnect:
            logger.info("Voice WebSocket disconnected")
        except Exception:
            logger.exception("Voice session failed")
            with suppress(Exception):
                await websocket.close(code=1011, reason="agent error")
        finally:
            if session_id:
                SessionEvents.unregister(session_id)

    return app


app = create_app()
