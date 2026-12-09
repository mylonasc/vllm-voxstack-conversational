"""Authentication helpers.

The service supports two client styles:

* ``Authorization: Bearer <key>`` / ``X-API-Key: <key>`` for HTTP calls.
* The OpenAI Realtime browser convention of putting the key in a WebSocket
  subprotocol: ``openai-insecure-api-key.<key>``.  This is required for browser
  clients because the WebSocket API cannot set arbitrary headers.

If ``SERVICE_API_KEY`` is unset, authentication is disabled.
"""

from __future__ import annotations

import secrets

from fastapi import HTTPException, Request, status
from starlette.websockets import WebSocket

from .config import Settings

OPENAI_INSECURE_KEY_PREFIX = "openai-insecure-api-key."


def constant_time_equals(left: str, right: str) -> bool:
    return secrets.compare_digest(left, right)


def parse_subprotocols(websocket: WebSocket) -> list[str]:
    header = websocket.headers.get("sec-websocket-protocol", "")
    return [item.strip() for item in header.split(",") if item.strip()]


def extract_openai_key(subprotocols: list[str]) -> str | None:
    for protocol in subprotocols:
        if protocol.startswith(OPENAI_INSECURE_KEY_PREFIX):
            return protocol[len(OPENAI_INSECURE_KEY_PREFIX) :]
    return None


def _bearer_token(authorization: str | None) -> str | None:
    if not authorization:
        return None
    scheme, _, token = authorization.partition(" ")
    if scheme.lower() != "bearer" or not token.strip():
        return None
    return token.strip()


def _http_token(request: Request) -> str | None:
    return _bearer_token(request.headers.get("authorization")) or request.headers.get("x-api-key")


def authenticate_http(request: Request, settings: Settings) -> None:
    """FastAPI dependency that enforces ``SERVICE_API_KEY`` when configured."""

    if not settings.service_api_key:
        return

    token = _http_token(request)
    if token and constant_time_equals(token, settings.service_api_key):
        return

    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid or missing API key",
        headers={"WWW-Authenticate": "Bearer"},
    )


def authenticate_websocket(
    websocket: WebSocket,
    settings: Settings,
) -> tuple[bool, str | None]:
    """Validate a WebSocket client and determine the upstream API key to use.

    Returns ``(authorised, upstream_api_key)``.  The upstream key is
    ``VLLM_API_KEY`` when configured, otherwise it is the key supplied by the
    client through the OpenAI insecure-key subprotocol.  That keeps the
    original browser client working even when vLLM is protected by ``--api-key``.
    """

    subprotocols = parse_subprotocols(websocket)
    openai_key = extract_openai_key(subprotocols)

    # The browser "insecure api key" is only a vLLM key when this gateway does
    # not have its own authentication or a configured upstream key.  When
    # SERVICE_API_KEY is set, that subprotocol carries the *service* key and
    # must never be forwarded to vLLM.
    if settings.vllm_api_key:
        upstream_key = settings.vllm_api_key
    elif settings.service_api_key:
        upstream_key = None
    else:
        upstream_key = openai_key

    if not settings.service_api_key:
        return True, upstream_key

    authorization = websocket.headers.get("authorization")
    token = _bearer_token(authorization)
    if token and constant_time_equals(token, settings.service_api_key):
        return True, upstream_key

    candidates = (
        websocket.query_params.get("api_key"),
        websocket.headers.get("x-api-key"),
        openai_key,
    )
    for candidate in candidates:
        if candidate and constant_time_equals(candidate, settings.service_api_key):
            return True, upstream_key

    return False, upstream_key
