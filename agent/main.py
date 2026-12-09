"""FastAPI entrypoint for the VoxStack voice agent.

* ``GET  /health`` liveness
* ``GET  /ready``  readiness (gateway reachable)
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
from fastapi import FastAPI, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

from . import __version__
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
            "Pipecat voice agent: gateway STT (Voxtral) + OpenAI LLM + "
            "gateway TTS (Qwen3-TTS)."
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
    ) -> None:
        if not settings.openai_api_key:
            await websocket.close(
                code=1011, reason="OPENAI_API_KEY is not configured"
            )
            return
        await websocket.accept()
        session_id = (session or "").strip() or None
        if session_id:
            # A fresh id per Talk; re-registering drops any stale queue.
            SessionEvents.register(session_id)
        try:
            await run_voice_session(websocket, settings, session_id)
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
