"""Service configuration.

All settings can be provided through environment variables.  The names are the
upper-case versions of the fields below, e.g. ``VLLM_BASE_URL`` or
``MAX_SESSIONS``.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Literal
from urllib.parse import urlencode, urlsplit, urlunsplit

from pydantic import AliasChoices, BaseModel, Field, HttpUrl, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Canonical engine families and their default *host* ports. Mirrors
# engines/ports.py (the gateway image does not ship the engines tree, so
# this table is duplicated here and kept in sync by tests/test_ports_registry.py).
# Custom-engine Dockerfiles listen on the same port inside the container.
ENGINE_FAMILIES: tuple[str, ...] = (
    "faster-whisper",
    "pocket-tts",
    "granite-turboctc",
    "qwen3-asr",
    "nemotron-streaming",
    "libra-tts",
    "cohere-transcribe",
    "kyutai-stt",
)

ENGINE_PORT_DEFAULTS: dict[str, int] = {
    "faster-whisper": 8019,
    "pocket-tts": 8016,
    "granite-turboctc": 8007,
    "qwen3-asr": 8012,
    "nemotron-streaming": 8018,
    "libra-tts": 8005,
    "cohere-transcribe": 8021,
    "kyutai-stt": 8022,
}

# Resident vLLM slots in the unplanned base stack.
RESIDENT_ENGINES: tuple[str, ...] = ("voxtral", "qwen3-tts")

# Role/runtime for custom families (gateway image has no factory import).
CUSTOM_ENGINE_ROLES: dict[str, str] = {
    "faster-whisper": "stt",
    "granite-turboctc": "stt",
    "qwen3-asr": "stt",
    "nemotron-streaming": "stt",
    "cohere-transcribe": "stt",
    "kyutai-stt": "stt",
    "pocket-tts": "tts",
    "libra-tts": "tts",
}


class EngineBinding(BaseModel):
    """A configured speech slot; URLs stay on the gateway side of the API."""

    id: str
    role: Literal["stt", "tts"]
    model: str | None = None
    base_url: HttpUrl
    runtime: Literal["custom-harness", "vllm", "vllm-omni"]
    default_language: str | None = None


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
        populate_by_name=True,
    )

    # ------------------------------------------------------------------
    # Public service
    # ------------------------------------------------------------------
    app_name: str = "voxstack-api"
    host: str = "0.0.0.0"
    port: int = Field(default=8100, ge=1, le=65535)
    log_level: str = "INFO"
    cors_origins: str = "*"
    service_api_key: str | None = None

    # ------------------------------------------------------------------
    # vLLM upstream (multi-model: Voxtral STT and Qwen3-TTS)
    # ------------------------------------------------------------------
    vllm_base_url: str = "http://127.0.0.1:8000"
    vllm_realtime_path: str = "/v1/realtime"
    vllm_tts_path: str = "/v1/audio/speech"
    vllm_api_key: str | None = None
    # Base URL of the engine serving TTS. When empty, the STT engine above is
    # used for TTS as well (single-engine setups). Inside Compose this points
    # at the dedicated `vllm-tts` service.
    vllm_tts_base_url: str = ""
    served_model: str = Field(
        default="mistralai/Voxtral-Mini-4B-Realtime-2602",
        validation_alias=AliasChoices("MODEL", "VOXTRAL_MODEL", "SERVED_MODEL"),
    )

    # Optional JSON file written by the vLLM supervisor after a model becomes
    # ready.  When set, the gateway sends the model recorded there instead of
    # ``MODEL``, so /v1/stream and batch requests keep working after an
    # operator switches models in the admin UI.  Inside Compose this points at
    # the shared ``vllm-admin`` volume; it is unset for host-only runs.
    admin_state_file: str | None = None
    # Same as above for the dedicated TTS engine (if any).  When unset, the
    # TTS endpoint defaults to ``current_model()``.
    admin_state_file_tts: str | None = None

    # Timeout for text-to-speech synthesis requests.
    tts_timeout: float = Field(default=300.0, gt=0)

    # Per-engine base URLs for the /engines/* proxy (e.g.
    # {"pocket-tts": "http://pocket:8000"}). Unlisted families fall back to
    # http://127.0.0.1:<canonical host port> from ENGINE_PORT_DEFAULTS.
    engine_base_urls: dict[str, str] = Field(default_factory=dict)
    # None preserves the unplanned resident workflow; a factory deployment
    # names every selected slot explicitly, including single-role setups.
    engine_bindings: list[EngineBinding] | None = None

    @field_validator("engine_bindings")
    @classmethod
    def _unique_bindings(cls, value: list[EngineBinding] | None) -> list[EngineBinding] | None:
        if value is not None:
            if len({item.id for item in value}) != len(value):
                raise ValueError("ENGINE_BINDINGS IDs must be unique")
            if any(not item.model or not item.model.strip() for item in value):
                raise ValueError("ENGINE_BINDINGS entries must identify the configured model")
        return value

    # Read timeout for proxied engine requests (interactive ceiling; bulk
    # transfers should go direct to the engine instead).
    engine_proxy_timeout: float = Field(default=300.0, gt=0)

    upstream_connect_timeout: float = Field(default=30.0, gt=0)
    upstream_ping_interval: float = Field(default=20.0, ge=0)
    upstream_ping_timeout: float = Field(default=20.0, ge=0)
    upstream_max_message_bytes: int = Field(default=16 * 1024 * 1024, gt=0)

    # ------------------------------------------------------------------
    # Session and audio limits
    # ------------------------------------------------------------------
    max_sessions: int = Field(default=4, ge=1)
    session_acquire_timeout: float = Field(default=0.25, ge=0)
    session_idle_timeout: float = Field(default=0.0, ge=0)
    max_audio_seconds: float = Field(default=600.0, ge=0)

    audio_chunk_bytes: int = Field(default=4096, ge=1)
    sample_rate: int = Field(default=16_000, ge=1)

    # ------------------------------------------------------------------
    # Batch uploads / ffmpeg
    # ------------------------------------------------------------------
    max_upload_bytes: int = Field(default=512 * 1024 * 1024, ge=1)
    batch_timeout: float = Field(default=600.0, gt=0)
    ffmpeg_bin: str = "ffmpeg"

    # Directory where POST /v1/voices stores cloning reference samples.
    # Must be shared with cloning-capable engines (e.g. a Compose volume)
    # so the minted ``clone:<id>`` reference resolves server-side.
    voices_dir: str = "data/voices"

    def engine_base_url(self, family: str) -> str:
        """Base URL for an engine family: explicit mapping wins, else localhost."""
        if family in self.engine_base_urls and self.engine_base_urls[family]:
            return self.engine_base_urls[family].rstrip("/")
        return f"http://127.0.0.1:{ENGINE_PORT_DEFAULTS[family]}"

    @field_validator("vllm_base_url")
    @classmethod
    def _strip_base_url(cls, value: str) -> str:
        value = value.strip().rstrip("/")
        if not value:
            raise ValueError("VLLM_BASE_URL must not be empty")
        return value

    @field_validator("vllm_tts_base_url")
    @classmethod
    def _strip_tts_base_url(cls, value: str) -> str:
        # Empty means "use the STT engine for TTS as well".
        return value.strip().rstrip("/")

    @field_validator("vllm_realtime_path", "vllm_tts_path")
    @classmethod
    def _normalise_path(cls, value: str) -> str:
        value = value.strip()
        return value if value.startswith("/") else f"/{value}"

    @field_validator("log_level")
    @classmethod
    def _normalise_log_level(cls, value: str) -> str:
        return value.strip().upper()

    @property
    def cors_origin_list(self) -> list[str]:
        if self.cors_origins.strip() == "*":
            return ["*"]
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    def upstream_http_url(self, path: str) -> str:
        path = path if path.startswith("/") else f"/{path}"
        return f"{self.vllm_base_url}{path}"

    def tts_base_url(self) -> str:
        """Base URL of the engine serving TTS (falls back to the STT engine)."""

        return self.vllm_tts_base_url.strip() or self.vllm_base_url

    def tts_http_url(self, path: str) -> str:
        path = path if path.startswith("/") else f"/{path}"
        return f"{self.tts_base_url()}{path}"

    def current_model(self) -> str:
        """Return the model vLLM is currently serving.

        The supervisor writes the last successfully loaded model to
        ``ADMIN_STATE_FILE``.  If the file is missing, unreadable or malformed
        we fall back to the configured ``MODEL`` (legacy ``VOXTRAL_MODEL``).
        """

        if not self.admin_state_file:
            return self.served_model
        try:
            payload = json.loads(
                Path(self.admin_state_file).read_text(encoding="utf-8")
            )
        except (OSError, ValueError):
            return self.served_model
        if isinstance(payload, dict):
            model = payload.get("model")
            if isinstance(model, str) and model.strip():
                return model.strip()
        return self.served_model

    def current_tts_model(self) -> str:
        """Return the model the TTS engine is currently serving.

        Reads ``ADMIN_STATE_FILE_TTS`` when set (the dedicated TTS engine's
        persisted choice); otherwise falls back to the STT ``current_model()``
        for single-engine setups.
        """

        if not self.admin_state_file_tts:
            return self.current_model()
        try:
            payload = json.loads(
                Path(self.admin_state_file_tts).read_text(encoding="utf-8")
            )
        except (OSError, ValueError):
            return self.current_model()
        if isinstance(payload, dict):
            model = payload.get("model")
            if isinstance(model, str) and model.strip():
                return model.strip()
        return self.current_model()

    @property
    def voxtral_model(self) -> str:
        """Deprecated alias for :attr:`served_model` (pre-rename env name)."""

        return self.served_model

    def upstream_ws_url(self, model: str | None = None) -> str:
        parts = urlsplit(self.vllm_base_url)
        scheme = "wss" if parts.scheme == "https" else "ws"
        base_path = parts.path.rstrip("/")
        path = f"{base_path}{self.vllm_realtime_path}"
        query = urlencode({"model": model}) if model else ""
        return urlunsplit((scheme, parts.netloc, path, query, ""))


@lru_cache
def get_settings() -> Settings:
    return Settings()
