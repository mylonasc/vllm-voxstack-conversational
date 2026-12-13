"""FastAPI entrypoint for the VoxStack voice agent.

* ``GET  /health`` liveness
* ``GET  /ready``  readiness (gateway reachable)
* ``GET  /v1/speech-options`` ready session-compatible bindings
* ``GET  /v1/voices`` default TTS voice catalog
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
    Query,
    Request,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

from . import __version__
from .capabilities import (
    active_tts_capabilities,
    fetch_inventory,
    fixed_endpoints,
    select_default_voice,
    select_session_speech,
    speech_options,
)
from .config import AgentSettings, get_settings
from .observe import SessionEvents
from .pipeline import run_voice_session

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
            "Pipecat voice agent: gateway batch STT + OpenAI LLM + gateway buffered TTS."
        ),
        version=__version__,
        lifespan=lifespan,
    )
    app.state.settings = settings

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

    @app.get("/v1/speech-options")
    async def session_options(request: Request) -> JSONResponse:
        fixed = fixed_endpoints(settings)
        try:
            rows = [] if all(fixed.values()) else await fetch_inventory(settings, request.app.state.http_client)
        except RuntimeError as exc:
            logger.exception("Failed to fetch speech inventory")
            return JSONResponse(status_code=503, content={"detail": "Service temporarily unavailable"})
        options = speech_options(settings, rows)
        return JSONResponse({
            "fixed": fixed, "stt": [] if fixed["stt"] else options["stt"],
            "tts": [] if fixed["tts"] else options["tts"],
            "fixed_voices": settings.tts_voice_list if fixed["tts"] else [],
            "fixed_voice": settings.tts_voice if fixed["tts"] else None,
            "voice_cloning": False,
        })

    @app.get("/v1/voices")
    async def list_voices(request: Request) -> dict[str, object]:
        """Legacy default-voice listing for clients not using speech options."""
        settings: AgentSettings = request.app.state.settings
        tts_caps = await active_tts_capabilities(settings, request.app.state.http_client)
        catalog = list(tts_caps.get("voices") or [])
        voices = catalog or settings.tts_voice_list
        return {
            "voices": voices,
            "cloned": [],
            "voice_cloning": False,
            "current": select_default_voice(settings, catalog),
        }

    @app.post("/v1/voices", status_code=400)
    async def upload_voice() -> dict[str, str]:
        return {"detail": "Agent voice cloning is unavailable: uploaded references cannot be resolved by the selected engine."}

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
        stt_engine: Annotated[str | None, Query(max_length=128)] = None,
        tts_engine: Annotated[str | None, Query(max_length=128)] = None,
        stt_model: Annotated[str | None, Query(max_length=256)] = None,
        tts_model: Annotated[str | None, Query(max_length=256)] = None,
        stt_language: Annotated[str | None, Query(max_length=32)] = None,
        tts_language: Annotated[str | None, Query(max_length=32)] = None,
    ) -> None:
        if not settings.openai_api_key:
            await websocket.close(
                code=1011, reason="OPENAI_API_KEY is not configured"
            )
            return
        try:
            rows = [] if all(fixed_endpoints(settings).values()) else await fetch_inventory(settings, websocket.app.state.http_client)
            speech = select_session_speech(
                settings, speech_options(settings, rows), voice=voice,
                stt_engine=stt_engine, stt_model=stt_model, stt_language=stt_language,
                tts_engine=tts_engine, tts_model=tts_model, tts_language=tts_language,
            )
        except (ValueError, RuntimeError) as exc:
            # Accept only to make the close reason visible to browsers. No
            # pipeline is constructed or audio processed on this path.
            await websocket.accept()
            reason = str(exc).encode("utf-8")[:123].decode("utf-8", errors="ignore")
            await websocket.close(code=1013 if isinstance(exc, RuntimeError) else 1008, reason=reason)
            return
        await websocket.accept()
        session_id = (session or "").strip() or None
        if session_id:
            # A fresh id per Talk; re-registering drops any stale queue.
            SessionEvents.register(session_id)
        try:
            await run_voice_session(websocket, settings, session_id, speech=speech)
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
