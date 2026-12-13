"""Configuration for the Pipecat voice-agent service.

Everything can be supplied through environment variables (upper-case field
names, e.g. ``OPENAI_API_KEY``). ``.env`` in the repo root is read when
present; Compose passes the agent variables explicitly.
"""

from __future__ import annotations

from functools import lru_cache

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class AgentSettings(BaseSettings):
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
    app_name: str = "voxstack-agent"
    host: str = "0.0.0.0"
    port: int = Field(default=8103, ge=1, le=65535)
    log_level: str = "INFO"

    # ------------------------------------------------------------------
    # VoxStack gateway (local STT + TTS engines)
    # ------------------------------------------------------------------
    # Base URL of the gateway; the agent uses its batch STT endpoint and TTS
    # endpoint. Inside Compose this is http://api:8100.
    gateway_base_url: str = "http://127.0.0.1:8100"
    gateway_api_key: str | None = None

    # STT model sent with batch requests. Empty means "let the gateway decide"
    # (its served model / persisted state).
    stt_model: str | None = None
    stt_language: str | None = None
    stt_timeout: float = Field(default=120.0, gt=0)
    # Full STT/TTS endpoint overrides (e.g. gateway /engines proxy URLs for
    # custom backends). When set, they win over gateway_base_url + fixed
    # paths, so a factory-planned custom pair runs with settings only.
    stt_url_override: str | None = Field(default=None, validation_alias="STT_URL")
    tts_url_override: str | None = Field(default=None, validation_alias="TTS_URL")

    # TTS voice and model sent with synthesis requests. Empty model means "let
    # the gateway decide" (its TTS engine's served model).
    tts_model: str | None = None
    tts_voice: str = "ryan"
    tts_language: str | None = None
    tts_timeout: float = Field(default=120.0, gt=0)

    # Comma-separated fixed voice catalog offered by the UI dropdown. Must be
    # voices the TTS engine actually serves (CustomVoice models ignore unknown
    # names with a 400) — the dropdown exists precisely so operators can only
    # pick valid ones instead of discovering this per request.
    tts_voices: str = "ryan"
    # Whether the TTS engine supports voice cloning from an audio prompt.
    # When true the UI also offers recording a sample, stored server-side and
    # selectable as clone:<id>. Qwen3-TTS CustomVoice does not clone.
    voice_cloning: bool = False

    @field_validator("voice_cloning", mode="before")
    @classmethod
    def _parse_bool(cls, value: object) -> object:
        # Env vars arrive as strings; an explicitly emptied AGENT_VOICE_CLONING
        # (compose passes VOICE_CLONING="") must mean false, not a crash.
        # Anything pydantic cannot parse itself still raises below.
        if value is None:
            return False
        if isinstance(value, str):
            text = value.strip().lower()
            if not text:
                return False
            if text in {"1", "true", "yes", "on"}:
                return True
            if text in {"0", "false", "no", "off"}:
                return False
        return value

    # ------------------------------------------------------------------
    # OpenAI LLM (the only cloud call in the pipeline)
    # ------------------------------------------------------------------
    openai_api_key: str | None = None
    openai_model: str = "gpt-4o"
    system_prompt: str = (
        "You are a helpful voice assistant. Your responses are spoken aloud, "
        "so keep them short, conversational and free of formatting, lists or "
        "emoji. Reply in the user's language."
    )

    @field_validator("system_prompt")
    @classmethod
    def _default_system_prompt(cls, value: str) -> str:
        # Compose passes AGENT_SYSTEM_PROMPT through as SYSTEM_PROMPT, empty
        # by default; an empty value means "use the built-in prompt".
        if value.strip():
            return value
        return (
            "You are a helpful voice assistant. Your responses are spoken aloud, "
            "so keep them short, conversational and free of formatting, lists or "
            "emoji. Reply in the user's language."
        )

    # ------------------------------------------------------------------
    # Pipeline audio
    # ------------------------------------------------------------------
    # Everything runs at 16 kHz mono PCM16: the browser demo records at 16 kHz
    # and the TTS output is resampled to it by Pipecat.
    sample_rate: int = Field(default=16000, ge=8000, le=48000)
    # Seconds of trailing silence appended to a VAD segment before STT, so the
    # transcription keeps the final word.
    stt_trailing_silence: float = Field(default=0.5, ge=0, le=2)

    @field_validator("gateway_base_url")
    @classmethod
    def _strip_base_url(cls, value: str) -> str:
        value = value.strip().rstrip("/")
        if not value:
            raise ValueError("GATEWAY_BASE_URL must not be empty")
        return value

    @field_validator("log_level")
    @classmethod
    def _normalise_log_level(cls, value: str) -> str:
        return value.strip().upper()

    @property
    def stt_url(self) -> str:
        if self.stt_url_override and self.stt_url_override.strip():
            return self.stt_url_override.strip().rstrip("/")
        return f"{self.gateway_base_url}/v1/audio/transcriptions"

    @property
    def tts_url(self) -> str:
        if self.tts_url_override and self.tts_url_override.strip():
            return self.tts_url_override.strip().rstrip("/")
        return f"{self.gateway_base_url}/v1/audio/speech"

    @property
    def tts_voice_list(self) -> list[str]:
        """Fixed voice catalog, cleaned of blanks and duplicates."""
        seen: list[str] = []
        for name in (self.tts_voices or "").split(","):
            name = name.strip()
            if name and name not in seen:
                seen.append(name)
        return seen or [self.tts_voice.strip() or "ryan"]


@lru_cache
def get_settings() -> AgentSettings:
    return AgentSettings()
