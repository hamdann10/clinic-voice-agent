import json
from datetime import date, time
from pathlib import Path
from typing import Literal

from pydantic import (
    BaseModel,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)
from pydantic_settings import BaseSettings, SettingsConfigDict
from zoneinfo import ZoneInfo


class ConfigError(Exception):
    ...


class IntegrationSettings(BaseSettings):
    """Railway integration settings with safe, never-raising defaults.

    ``CLINIC_BOT_URL`` points at the single-writer Clinic-Bot service and
    ``INTERNAL_API_KEY`` authenticates every internal request. Blank values
    simply leave the store disabled; they are not a configuration error, so the
    voice agent can boot on Railway with only these two variables.
    """

    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    CLINIC_BOT_URL: str = "https://clinic-bot.up.railway.app"
    INTERNAL_API_KEY: str = ""
    # Optional legacy Google credential blob. It is never required and is only
    # read by the retired GoogleBookingStore for backwards compatibility.
    GOOGLE_CREDENTIALS_JSON: str = ""

    @property
    def clinic_bot_url(self) -> str:
        return self.CLINIC_BOT_URL.strip()

    @property
    def internal_api_key(self) -> str:
        return self.INTERNAL_API_KEY.strip()

    @property
    def google_credentials_json(self) -> str:
        return self.GOOGLE_CREDENTIALS_JSON.strip()

    @property
    def clinic_bot_enabled(self) -> bool:
        return bool(self.clinic_bot_url and self.internal_api_key)


Weekday = Literal["mon", "tue", "wed", "thu", "fri", "sat", "sun"]
HourWindow = tuple[time, time]

REQUIRED_FILLER_IDS = {"greeting", "checking", "booking", "still_there", "tech_error"}

_PREFIXES = ("dr.", "dr", "doctor", "ഡോക്ടർ")


def _norm(value: str) -> str:
    return value.strip().casefold()


def _strip_prefix(value: str) -> str:
    for prefix in _PREFIXES:
        if value.startswith(prefix):
            rest = value[len(prefix):]
            if not rest or rest[0].isspace():
                return rest.strip()
    return value


def _validate_windows(windows: list[HourWindow], label: str) -> None:
    for start, end in windows:
        if not start < end:
            raise ConfigError(f"{label}: window start must be before end")
    ordered = sorted(windows, key=lambda window: window[0])
    for (_s1, e1), (s2, _e2) in zip(ordered, ordered[1:]):
        if e1 > s2:
            raise ConfigError(f"{label}: overlapping working hours")


class ClinicInfo(BaseModel):
    name: str
    name_ml: str
    receptionist_name_ml: str
    timezone: str = "Asia/Kolkata"
    address_ml: str = ""

    @field_validator("timezone")
    @classmethod
    def _check_timezone(cls, value: str) -> str:
        try:
            ZoneInfo(value)
        except Exception as exc:  # noqa: BLE001 - normalize to ConfigError
            raise ConfigError(f"unknown timezone: {value!r}") from exc
        return value


class KnowledgeBaseEntry(BaseModel):
    """One row of the clinic's ``Clinic_KB`` sheet, embedded read-only."""

    category: str = ""
    topic: str
    details: str
    price_range: str = ""
    downtime: str = ""
    active: bool = True


class Doctor(BaseModel):
    id: str = Field(pattern=r"^[a-z0-9_]{2,40}$")
    display_name: str
    display_name_ml: str
    specialty: str
    specialty_ml: str
    aliases: list[str]
    calendar_id: str
    working_hours: dict[Weekday, list[HourWindow]] | None = None


class SpeechConfig(BaseModel):
    language_code: Literal["ml-IN"] = "ml-IN"
    stt_model: Literal["saaras:v4"] = "saaras:v4"
    stt_mode: Literal["codemix", "transcribe"] = "codemix"
    stt_stream_type: Literal["fast", "balanced"] = "fast"
    stt_silence_duration_ms: int = Field(700, ge=300, le=2000)
    stt_min_speech_duration_ms: int = Field(250, ge=100, le=1000)
    stt_vad_threshold: float = Field(0.3, ge=0.0, le=1.0)
    tts_model: Literal["bulbul:v3", "bulbul:v4-flash"] = "bulbul:v3"
    tts_speaker: str = "pooja"
    tts_pace: float = Field(1.0, ge=0.5, le=2.0)
    tts_enable_preprocessing: bool = True

    @model_validator(mode="after")
    def _check_tts_model(self) -> "SpeechConfig":
        if (
            self.tts_model == "bulbul:v4-flash"
            and self.language_code == "ml-IN"
            and "_ml_" not in self.tts_speaker
        ):
            raise ConfigError("bulbul:v4-flash has no ml-IN persona; use bulbul:v3")
        return self


class FillerPhrase(BaseModel):
    id: Literal["greeting", "checking", "booking", "still_there", "tech_error"]
    text: str = Field(min_length=1, max_length=300)


class ClinicConfig(BaseModel):
    clinic: ClinicInfo
    slot_minutes: Literal[10, 15, 20, 30]
    booking_horizon_days: int = Field(ge=1, le=60)
    min_lead_minutes: int = Field(ge=0, le=240)
    max_slots_offered: int = Field(ge=1, le=5)
    default_service: str = Field(default="Skin Consultation", min_length=1)
    working_hours: dict[Weekday, list[HourWindow]]
    holidays: list[date]
    doctors: list[Doctor] = Field(min_length=1)
    keyterms: list[str] = Field(max_length=50)
    knowledge_base: list[KnowledgeBaseEntry] = Field(default_factory=list)
    speech: SpeechConfig
    greeting_ml: str
    fillers: list[FillerPhrase]

    @model_validator(mode="after")
    def _check_config(self) -> "ClinicConfig":
        doctor_ids = [doctor.id for doctor in self.doctors]
        if len(doctor_ids) != len(set(doctor_ids)):
            raise ConfigError("duplicate doctor id")

        for term in self.keyterms:
            if len(term) > 64:
                raise ConfigError("keyterm too long (max 64 chars)")

        for day, windows in self.working_hours.items():
            _validate_windows(windows, f"clinic working_hours[{day}]")
        for doctor in self.doctors:
            if doctor.working_hours:
                for day, windows in doctor.working_hours.items():
                    _validate_windows(windows, f"doctor {doctor.id} working_hours[{day}]")

        filler_ids = [filler.id for filler in self.fillers]
        if len(filler_ids) != len(REQUIRED_FILLER_IDS) or set(filler_ids) != REQUIRED_FILLER_IDS:
            raise ConfigError(
                "fillers must contain each of the 5 required ids exactly once"
            )

        if self.greeting_ml != self.filler_text("greeting"):
            raise ConfigError("greeting_ml must equal the greeting filler text")

        return self

    def hours_for(self, doctor: Doctor, weekday: Weekday) -> list[HourWindow]:
        if doctor.working_hours is not None:
            return list(doctor.working_hours.get(weekday, []))
        return list(self.working_hours.get(weekday, []))

    def resolve_doctor(self, name: str | None) -> Doctor | None:
        if name is None:
            return None
        raw = _norm(name)
        if not raw:
            return None

        candidates = [raw]
        stripped = _strip_prefix(raw)
        if stripped != raw:
            candidates.append(stripped)

        for candidate in candidates:
            for doctor in self.doctors:
                keys = [
                    _norm(doctor.id),
                    _norm(doctor.display_name),
                    _norm(doctor.display_name_ml),
                    *(_norm(alias) for alias in doctor.aliases),
                ]
                if candidate in keys:
                    return doctor

        for doctor in self.doctors:
            for alias in doctor.aliases:
                needle = _norm(alias)
                if needle and needle in raw:
                    return doctor

        return None

    def filler_text(self, filler_id: str) -> str:
        for filler in self.fillers:
            if filler.id == filler_id:
                return filler.text
        raise ConfigError(f"missing filler id: {filler_id}")


def load_clinic_config(path: Path) -> ClinicConfig:
    try:
        raw = Path(path).read_text(encoding="utf-8")
        data = json.loads(raw)
        return ClinicConfig.model_validate(data)
    except FileNotFoundError as exc:
        raise ConfigError(f"clinic config not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ConfigError(f"invalid JSON in clinic config {path}: {exc}") from exc
    except ValidationError as exc:
        raise ConfigError(f"invalid clinic config {path}: {exc}") from exc
