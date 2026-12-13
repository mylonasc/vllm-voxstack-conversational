"""FastAPI admin service for the VoxStack multi-model gateway.

Run with::

    uvicorn admin.main:app --host 0.0.0.0 --port 8101

Public surface:

* ``GET  /``                     static dashboard
* ``GET  /health``               liveness
* ``GET  /api/info``             service metadata + demo links (no auth)
* ``GET  /api/status``           supervisor state + vLLM models/metrics
* ``GET  /api/logs``             tail of the vLLM process log
* ``GET  /api/catalog``          curated multi-model catalog
* ``POST /api/models/load``      load a model through the supervisor
* ``POST /api/models/unload``    stop vLLM and free the GPU
* ``POST /api/models/restart``   restart vLLM with its current arguments

All ``/api/*`` routes except ``/api/info`` require ``ADMIN_API_KEY`` when it is
configured.
"""

from __future__ import annotations

import logging
import secrets
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any
from urllib.parse import urlparse

import httpx
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from . import __version__
from .catalog import catalog
from .config import AdminSettings, get_settings
from .metrics import summarize_metrics

logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).parent / "static"


def _configure_logging(settings: AdminSettings) -> None:
    logging.basicConfig(
        level=getattr(logging, settings.log_level, logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


def _json_or_none(response: httpx.Response) -> Any:
    try:
        return response.json()
    except ValueError:
        return None


def _detail(response: httpx.Response) -> str:
    payload = _json_or_none(response)
    if isinstance(payload, dict) and payload.get("detail"):
        return str(payload["detail"])
    text = response.text.strip()
    return text[:500] if text else response.reason_phrase


def _unreachable_detail(
    current: AdminSettings, engine: str | None, supervisor_url: str, exc: Exception
) -> str:
    """Explain a dead engine supervisor in operator terms.

    A bare errno (``[Errno -3] Temporary failure in name resolution``) means
    the engine container is not on the network — almost always "never
    started", not a network problem. Name the engine, the URL and the
    service to start.
    """

    service = urlparse(supervisor_url).hostname or "supervisor"
    label = "TTS" if _is_tts_engine(engine) else "STT"
    return (
        f"{label} engine supervisor unreachable at {supervisor_url} ({exc}) — "
        f"is the {service} service running? "
        f"Start it with `docker compose up -d {service}`."
    )


_TTS_ENGINE_ALIASES = {"tts", "qwen", "qwen3-tts"}
_STT_ENGINE_ALIASES = {"stt", "voxtral"}


def _normalize_engine(value: str | None) -> str:
    return (value or "").strip().lower().replace("_", "-")


def _is_tts_engine(engine: str | None) -> bool:
    return _normalize_engine(engine) in _TTS_ENGINE_ALIASES


def _is_stt_engine(engine: str | None) -> bool:
    text = _normalize_engine(engine)
    return text in _STT_ENGINE_ALIASES or text == ""


def _validate_engine_param(engine: str | None) -> str:
    """Return "stt"|"tts" for a valid engine selector, else raise 400.

    Empty/None defaults to the STT slot (back-compat). Unknown values are
    rejected instead of silently defaulting to STT.
    """
    if _is_tts_engine(engine):
        return "tts"
    if _is_stt_engine(engine):
        return "stt"
    raise HTTPException(
        status_code=400,
        detail=(
            f"unknown engine {engine!r}: expected 'stt' (or 'voxtral') "
            "or 'tts' (or 'qwen3-tts')"
        ),
    )


def _validate_load_for_supervisor(payload: dict[str, Any], slot: str) -> None:
    """Guard the vLLM supervisor control path (P0 safety).

    Rejects catalog-known custom-harness models (they need ``factory up`` /
    docker, never ``vllm serve``), role mismatches, and non-vLLM runtimes
    before any supervisor HTTP call. Unknown ids fall through to the
    supervisor (format-validated there) to preserve back-compat.
    """
    model = payload.get("model") if isinstance(payload, dict) else None
    if not isinstance(model, str) or not model.strip():
        raise HTTPException(status_code=400, detail="model is required")
    model_id = model.strip()
    try:
        from factory.catalog import get_model
    except ImportError:
        return
    try:
        spec = get_model(model_id)
    except Exception:
        return
    if spec is None:
        return
    runtime = getattr(spec, "runtime", None)
    role = getattr(spec, "role", None)
    if runtime == "custom-harness":
        family = getattr(spec, "family", "custom")
        raise HTTPException(
            status_code=400,
            detail=(
                f"model {model_id!r} is a custom-harness engine "
                f"(family {family!r}): it cannot be loaded via the vLLM "
                "supervisor. Use `python -m factory plan/up` and "
                "`docker compose -f deploy/compose.yaml -f "
                "compose.factory.yaml up -d` to start it, or pick a "
                "vLLM/vLLM-Omni model for this slot."
            ),
        )
    if runtime not in ("vllm", "vllm-omni"):
        raise HTTPException(
            status_code=400,
            detail=(
                f"model {model_id!r} uses runtime {runtime!r}: only "
                "'vllm'/'vllm-omni' models can be loaded via the supervisor."
            ),
        )
    expected_role = "tts" if slot == "tts" else "stt"
    if role != expected_role:
        raise HTTPException(
            status_code=422,
            detail=(
                f"model {model_id!r} has role {role!r} but the "
                f"{slot.upper()} slot requires role {expected_role!r}."
            ),
        )


def public_links(settings: AdminSettings) -> dict[str, str]:
    """Browser-reachable entry points rendered by the dashboard.

    The full interactive pipeline is the voice agent (microphone -> gateway
    STT -> LLM -> gateway TTS -> speaker); the gateway docs and the
    standalone STT/TTS demos expose its individual stages for testing.
    """

    links = {
        "gateway_docs": f"{settings.gateway_public_url}/docs",
        "gateway_health": f"{settings.gateway_public_url}/health",
        "agent_health": f"{settings.agent_public_url}/health",
    }
    if settings.demos_public_url:
        demos = settings.demos_public_url
        links.update(
            {
                # The full modular pipeline: agent service + browser client.
                "agent_pipeline": f"{demos}/agent.html",
                "stt_demo": f"{demos}/index.html",
                "tts_demo": f"{demos}/tts.html",
            }
        )
    return links


async def _get(
    client: httpx.AsyncClient,
    url: str,
    *,
    headers: dict[str, str],
    timeout: float,
) -> tuple[httpx.Response | None, str | None]:
    try:
        return await client.get(url, headers=headers, timeout=timeout), None
    except httpx.HTTPError as exc:
        return None, f"{type(exc).__name__}: {exc}"


def create_app(settings: AdminSettings | None = None) -> FastAPI:
    """Build the admin application (settings can be supplied by tests)."""

    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        _configure_logging(settings)
        app.state.settings = settings
        app.state.http_client = httpx.AsyncClient(
            timeout=httpx.Timeout(settings.request_timeout)
        )
        app.state.started_at = time.time()
        logger.info(
            "Starting %s v%s (supervisor=%s, vllm=%s, auth=%s)",
            settings.app_name,
            __version__,
            settings.supervisor_url,
            settings.vllm_url,
            "on" if settings.admin_api_key else "off",
        )
        try:
            yield
        finally:
            await app.state.http_client.aclose()
            logger.info("Stopped %s", settings.app_name)

    app = FastAPI(
        title="VoxStack Admin",
        description=(
            "Dashboard and control plane for the VoxStack speech gateway and "
            "the vLLM process it depends on."
        ),
        version=__version__,
        lifespan=lifespan,
    )
    app.state.settings = settings

    async def require_admin(request: Request) -> None:
        expected = request.app.state.settings.admin_api_key
        if not expected:
            return
        supplied = request.headers.get("x-admin-key")
        if not supplied:
            scheme, _, token = request.headers.get("authorization", "").partition(" ")
            if scheme.lower() == "bearer":
                supplied = token.strip()
        if supplied and secrets.compare_digest(supplied, expected):
            return
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing admin API key",
            headers={"WWW-Authenticate": "Bearer"},
        )

    # ------------------------------------------------------------------
    # Metadata / health
    # ------------------------------------------------------------------
    @app.get("/health")
    async def health(request: Request) -> dict[str, object]:
        return {
            "status": "ok",
            "service": request.app.state.settings.app_name,
            "version": __version__,
            "uptime_seconds": round(time.time() - request.app.state.started_at, 1),
        }

    @app.get("/api/info", include_in_schema=False)
    async def info(request: Request) -> dict[str, object]:
        current: AdminSettings = request.app.state.settings
        return {
            "service": current.app_name,
            "version": __version__,
            "auth_required": bool(current.admin_api_key),
            "links": public_links(current),
        }

    # ------------------------------------------------------------------
    # Status / metrics
    # ------------------------------------------------------------------
    async def _collect_engine(
        client: httpx.AsyncClient,
        current: AdminSettings,
        supervisor_url: str,
        vllm_url: str,
    ) -> tuple[dict[str, Any], dict[str, Any], str | None]:
        supervisor_response, supervisor_error = await _get(
            client,
            f"{supervisor_url}/status",
            headers=current.supervisor_headers,
            timeout=current.request_timeout,
        )
        models_response, models_error = await _get(
            client,
            f"{vllm_url}/v1/models",
            headers=current.vllm_headers,
            timeout=current.request_timeout,
        )
        metrics_response, metrics_error = await _get(
            client,
            f"{vllm_url}/metrics",
            headers=current.vllm_headers,
            timeout=current.request_timeout,
        )

        supervisor: dict[str, Any]
        if supervisor_response is None:
            supervisor = {"reachable": False, "error": supervisor_error}
        elif supervisor_response.status_code != 200:
            supervisor = {
                "reachable": False,
                "status_code": supervisor_response.status_code,
                "error": _detail(supervisor_response),
            }
        else:
            payload = _json_or_none(supervisor_response)
            supervisor = payload if isinstance(payload, dict) else {}
            supervisor["reachable"] = True

        vllm: dict[str, Any] = {
            "reachable": False,
            "models": [],
            "metrics": {"available": False},
            "error": None,
        }
        if models_response is not None and models_response.status_code == 200:
            payload = _json_or_none(models_response) or {}
            data = payload.get("data") if isinstance(payload, dict) else None
            if isinstance(data, list):
                vllm["models"] = [
                    item.get("id")
                    for item in data
                    if isinstance(item, dict) and item.get("id")
                ]
            vllm["reachable"] = True
        elif models_response is not None:
            vllm["error"] = f"/v1/models returned HTTP {models_response.status_code}"
        else:
            vllm["error"] = models_error

        if metrics_response is not None and metrics_response.status_code == 200:
            vllm["metrics"] = summarize_metrics(metrics_response.text)
            vllm["reachable"] = True
        elif metrics_error and not vllm["error"]:
            vllm["error"] = metrics_error

        active_model = supervisor.get("model")
        if not active_model and vllm["models"]:
            active_model = vllm["models"][0]

        return supervisor, vllm, active_model

    def _tts_configured(current: AdminSettings) -> bool:
        return bool(current.supervisor_tts_url or current.vllm_tts_url)

    @app.get("/api/status", dependencies=[Depends(require_admin)])
    async def status(request: Request) -> dict[str, Any]:
        current: AdminSettings = request.app.state.settings
        client: httpx.AsyncClient = request.app.state.http_client

        supervisor, vllm, active_model = await _collect_engine(
            client, current, current.supervisor_url, current.vllm_url
        )

        body: dict[str, Any] = {
            "timestamp": time.time(),
            "admin": {
                "version": __version__,
                "auth_required": bool(current.admin_api_key),
            },
            "supervisor": supervisor,
            "vllm": vllm,
            "active_model": active_model,
            "tts_configured": _tts_configured(current),
            "supervisor_tts": {"configured": False},
            "vllm_tts": {"configured": False},
            "active_model_tts": None,
        }

        if _tts_configured(current):
            supervisor_tts, vllm_tts, active_model_tts = await _collect_engine(
                client,
                current,
                current.supervisor_tts_url or current.supervisor_url,
                current.vllm_tts_url or current.vllm_url,
            )
            body["supervisor_tts"] = supervisor_tts
            body["vllm_tts"] = vllm_tts
            body["active_model_tts"] = active_model_tts

        return body

    # ------------------------------------------------------------------
    # Logs and catalog
    # ------------------------------------------------------------------
    @app.get("/api/logs", dependencies=[Depends(require_admin)])
    async def logs(
        request: Request,
        lines: Annotated[int, Query(ge=1, le=2000)] | None = None,
        engine: Annotated[str | None, Query()] = None,
    ) -> dict[str, Any]:
        current: AdminSettings = request.app.state.settings
        supervisor_url = _supervisor_url_for(current, engine)
        client: httpx.AsyncClient = request.app.state.http_client
        count = lines or current.logs_default_lines
        response, error = await _get(
            client,
            f"{supervisor_url}/logs",
            headers=current.supervisor_headers,
            timeout=current.request_timeout,
        )
        if response is None:
            raise HTTPException(
                status_code=502,
                detail=f"supervisor unreachable: {error}",
            )
        if response.status_code != 200:
            raise HTTPException(
                status_code=response.status_code,
                detail=_detail(response),
            )
        payload = _json_or_none(response)
        if not isinstance(payload, dict):
            raise HTTPException(status_code=502, detail="invalid supervisor response")
        payload["lines"] = list(payload.get("lines", []))[-count:]
        return payload

    @app.get("/api/catalog", dependencies=[Depends(require_admin)])
    async def model_catalog() -> dict[str, Any]:
        return {"models": catalog()}

    # ------------------------------------------------------------------
    # Control
    # ------------------------------------------------------------------
    def _supervisor_url_for(current: AdminSettings, engine: str | None) -> str:
        """Resolve which supervisor a control/logs call targets.

        ``engine="tts"`` (or ``qwen``/``qwen3-tts``) selects the dedicated
        TTS engine; empty/``stt``/``voxtral`` selects STT. Unknown values
        raise 400 instead of silently defaulting to STT.
        """

        slot = _validate_engine_param(engine)
        if slot == "tts":
            if not current.supervisor_tts_url:
                raise HTTPException(
                    status_code=400, detail="no TTS engine configured"
                )
            return current.supervisor_tts_url
        return current.supervisor_url

    async def _forward_control(
        request: Request,
        path: str,
        payload: dict[str, Any] | None,
    ) -> JSONResponse:
        current: AdminSettings = request.app.state.settings
        client: httpx.AsyncClient = request.app.state.http_client
        engine = payload.pop("engine", None) if payload else None
        supervisor_url = _supervisor_url_for(current, engine)
        try:
            response = await client.post(
                f"{supervisor_url}{path}",
                headers=current.supervisor_headers,
                json=payload,
                timeout=current.control_timeout,
            )
        except httpx.HTTPError as exc:
            raise HTTPException(
                status_code=502,
                detail=_unreachable_detail(current, engine, supervisor_url, exc),
            ) from exc

        body = _json_or_none(response)
        if not isinstance(body, dict):
            body = {"detail": _detail(response)}
        if response.status_code >= 400:
            raise HTTPException(
                status_code=response.status_code,
                detail=str(body.get("detail") or _detail(response)),
            )
        return JSONResponse(status_code=response.status_code, content=body)

    @app.post("/api/models/load", dependencies=[Depends(require_admin)])
    async def load_model(
        request: Request,
        payload: dict[str, Any],
    ) -> JSONResponse:
        # The payload may carry "engine": "tts" to target the TTS engine; it
        # is stripped before forwarding to the supervisor. Guard first so a
        # custom-harness id can never be misrouted into `vllm serve`.
        body = dict(payload)
        engine_raw = body.get("engine")
        slot = _validate_engine_param(
            engine_raw if isinstance(engine_raw, str) or engine_raw is None else str(engine_raw)
        )
        _validate_load_for_supervisor(body, slot)
        return await _forward_control(request, "/load", body)

    @app.post("/api/models/plan", dependencies=[Depends(require_admin)])
    async def plan_model(
        request: Request,
        payload: dict[str, Any] | None = None,
    ) -> JSONResponse:
        # Dry-run preview: translate the load payload through the factory
        # bridge without touching any supervisor. Additive only; the
        # load/unload/restart forwarding path above is unchanged.
        try:
            from factory.admin_bridge import admin_load_to_actions
        except ImportError as exc:
            raise HTTPException(
                status_code=501, detail="factory not installed"
            ) from exc
        try:
            result = admin_load_to_actions(dict(payload or {}))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if "errors" in result:
            return JSONResponse(
                status_code=422,
                content={"detail": "invalid selection", "errors": result["errors"]},
            )
        return JSONResponse(status_code=200, content=result)

    @app.post("/api/models/unload", dependencies=[Depends(require_admin)])
    async def unload_model(
        request: Request,
        payload: dict[str, Any] | None = None,
    ) -> JSONResponse:
        return await _forward_control(request, "/unload", dict(payload or {}))

    @app.post("/api/models/restart", dependencies=[Depends(require_admin)])
    async def restart_model(
        request: Request,
        payload: dict[str, Any] | None = None,
    ) -> JSONResponse:
        return await _forward_control(request, "/restart", dict(payload or {}))

    # ------------------------------------------------------------------
    # Static dashboard
    # ------------------------------------------------------------------
    if STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html", media_type="text/html")

    return app


app = create_app()
