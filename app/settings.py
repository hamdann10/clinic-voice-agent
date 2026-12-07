from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    sarvam_api_key: SecretStr
    sarvam_base_url: str = "https://api.sarvam.ai/v1"
    sarvam_model: str = "sarvam-105b-conversations"
    sarvam_temperature: float = Field(0.3, ge=0.0, le=1.0)
    sarvam_reasoning_effort: Literal["low", "medium", "high"] = "low"
    sarvam_timeout_s: float = 10.0
    groq_api_key: SecretStr
    groq_model: str = "openai/gpt-oss-120b"
    groq_fallback_model: str = "openai/gpt-oss-20b"
    groq_reasoning_effort: Literal["low", "medium", "high"] = "low"
    groq_temperature: float = Field(0.3, ge=0.0, le=1.0)
    groq_timeout_s: float = 10.0
    booking_store: Literal["google", "memory"] = "google"
    google_service_account_file: Path = Path("credentials/service_account.json")
    google_sheet_id: str = ""
    google_sheet_appointments_tab: str = "Appointments"
    google_sheet_callbacks_tab: str = "Callbacks"
    clinic_config_path: Path = Path("clinic_config.json")
    host: str = "127.0.0.1"
    port: int = 8000
    log_level: str = "INFO"
    latency_log_path: Path = Path("logs/latency.jsonl")
    sheets_failed_log_path: Path = Path("logs/sheets_failed.jsonl")
    max_session_seconds: int = 900


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
