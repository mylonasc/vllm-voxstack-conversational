"""Configuration for the admin service.

All settings can be supplied through environment variables.  The names are the
upper-case versions of the fields below, e.g. ``SUPERVISOR_URL`` or
``ADMIN_API_KEY``.
"""

from __future__ import annotations

from functools import lru_cache

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class AdminSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # ------------------------------------------------------------------
    # Public admin service
    # ------------------------------------------------------------------
    app_name: str = "voxstack-admin"
    host: str = "0.0.0.0"
    port: int = Field(default=8101, ge=1, le=65535)
    log_level: str = "INFO"

    # When set, every /api/* call must present this key as
    # ``Authorization: Bearer <key>`` or ``X-Admin-Key: <key>``.  The static
    # dashboard itself is always served so that the browser can prompt for it.
    admin_api_key: str | None = None

    # ------------------------------------------------------------------
    # Upstreams
    # ------------------------------------------------------------------
    # Supervisor control plane inside the vLLM container (never published).
    supervisor_url: str = "http://127.0.0.1:8001"
    supervisor_api_key: str | None = None
    # Optional second supervisor for the dedicated TTS engine. When unset, the
    # admin UI manages a single engine and all TTS fields report unconfigured.
    supervisor_tts_url: str | None = None

    # vLLM OpenAI server, used for /v1/models and /metrics.
    vllm_url: str = "http://127.0.0.1:8000"
    vllm_api_key: str | None = None
    # Optional second vLLM server (dedicated TTS engine).
    vllm_tts_url: str | None = None

    # Server-side inventory endpoint base URL, not the public browser link.
    gateway_inventory_url: str | None = None
    gateway_inventory_api_key: str | None = None

    # ------------------------------------------------------------------
    # Public links (dashboard "Demos & pipeline" card)
    # ------------------------------------------------------------------
    # Browser-reachable base URLs for the gateway, the voice agent and the
    # standalone browser demos. These are only rendered as links in the
    # dashboard; the admin service itself never calls them. Empty (or unset
    # demos) hides the corresponding links.
    gateway_public_url: str = "http://127.0.0.1:8100"
    agent_public_url: str = "http://127.0.0.1:8103"
    demos_public_url: str | None = "http://127.0.0.1:5173"

    # Status reads should be fast; control calls may involve stopping a model.
    request_timeout: float = Field(default=10.0, gt=0)
    control_timeout: float = Field(default=60.0, gt=0)
    logs_default_lines: int = Field(default=200, ge=1, le=2000)
    status_cache_seconds: float = Field(default=0.0, ge=0)

    @field_validator("supervisor_url", "vllm_url")
    @classmethod
    def _strip_url(cls, value: str) -> str:
        value = value.strip().rstrip("/")
        if not value:
            raise ValueError("upstream URLs must not be empty")
        return value

    @field_validator("gateway_public_url", "agent_public_url", "demos_public_url", "gateway_inventory_url")
    @classmethod
    def _strip_public_url(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip().rstrip("/")
        return value or None

    @field_validator("log_level")
    @classmethod
    def _normalise_log_level(cls, value: str) -> str:
        return value.strip().upper()

    @property
    def supervisor_headers(self) -> dict[str, str]:
        return (
            {"X-Admin-Key": self.supervisor_api_key}
            if self.supervisor_api_key
            else {}
        )

    @property
    def vllm_headers(self) -> dict[str, str]:
        return (
            {"Authorization": f"Bearer {self.vllm_api_key}"}
            if self.vllm_api_key
            else {}
        )


@lru_cache
def get_settings() -> AdminSettings:
    return AdminSettings()
